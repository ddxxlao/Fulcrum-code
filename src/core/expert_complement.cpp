#include "hero/core/expert_source.hpp"
#include <cuda_runtime.h>
#include "hero/core/pinned.hpp"
#include "hero/kernels/cpu/pool.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include "hero/platform/memory.hpp"
#include "hero/platform/aux_cpus.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <limits>
#include <thread>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cerrno>
#include <linux/aio_abi.h>
#include <sched.h>
#include <sys/syscall.h>
#endif

namespace hero::core {

namespace {
bool free_memory_bytes(uint64_t& bytes) {
#if defined(__linux__)
    std::ifstream info("/proc/meminfo");
    if (!info) return false;
    std::stringstream text;
    text << info.rdbuf();
    bytes = detail::meminfo_bytes(text.str(), "MemFree");
    if (bytes == 0) return false;

    std::vector<uint64_t> nodes;
    for (int n = 0; n < 64; ++n) {
        std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
        if (!node) break;
        std::string line;
        while (std::getline(node, line)) {
            std::istringstream f(line);
            std::string a, id, key;
            uint64_t kb = 0;
            if (f >> a >> id >> key >> kb && key == "MemFree:") { nodes.push_back(kb * 1024); break; }
        }
    }
    bytes = detail::numa_pin_free(bytes, nodes);
    return bytes > 0;
#else
    bytes = 0;
    return false;
#endif
}

void log_complement_memory(const char* stage, uint64_t requested) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        std::fprintf(stderr, "FileExpertSource: %s: GlobalMemoryStatusEx failed (error %lu)\n", stage, GetLastError());
        return;
    }
    std::fprintf(stderr, "FileExpertSource: %s: requested %.2f GiB, available RAM %.2f GiB, available commit %.2f GiB "
                         "(limit %.2f GiB), available virtual address space %.2f GiB\n",
                 stage, (double) requested / 1073741824.0, (double) status.ullAvailPhys / 1073741824.0,
                 (double) status.ullAvailPageFile / 1073741824.0, (double) status.ullTotalPageFile / 1073741824.0,
                 (double) status.ullAvailVirtual / 1073741824.0);
#else
    (void) stage;
    (void) requested;
#endif
}

#if defined(__linux__)

struct NumaComplementPlacement {
    bool place = false;
    int nodes[2] = {-1, -1};
    int core[2] = {-1, -1};
    std::vector<std::pair<uint64_t, uint64_t>> ranges[2];
    uint64_t slice_bytes[2] = {0, 0};
    std::vector<uint64_t> free_before;
    std::vector<uint64_t> free_after;
    std::atomic<bool> pin_failed{false};
    std::chrono::steady_clock::time_point t0;

    static std::vector<uint64_t> node_free() {

        std::vector<uint64_t> out;
        for (int n = 0; n < 64; ++n) {
            std::ifstream node("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
            if (!node) break;
            std::string line;
            uint64_t kb = 0;
            while (std::getline(node, line)) {
                std::istringstream f(line);
                std::string a, id, key;
                if (f >> a >> id >> key >> kb && key == "MemFree:") break;
                kb = 0;
            }
            out.push_back(kb * 1024);
        }
        return out;
    }
    static std::string free_text(const std::vector<uint64_t>& free) {
        std::string s;
        char buf[64];
        for (size_t n = 0; n < free.size(); ++n) {
            std::snprintf(buf, sizeof buf, "%snode %zu %.2f GiB", n ? ", " : "", n, (double) free[n] / 1073741824.0);
            s += buf;
        }
        return s;
    }

    void init(const std::vector<uint64_t>& offsets, int64_t n_expert, const std::vector<uint64_t>& blob_bytes,
              const std::vector<uint64_t>& role_bytes) {

        const auto& plan = hero::kernels::cpu::active_numa_split();
        if (!plan.on || plan.test) return;
        free_before = node_free();
        const char* why = nullptr;
        if (role_bytes.size() != 3 * blob_bytes.size()) why = "this pack has no per-role byte sizes (not a GGUF-mapped native pack)";
        for (size_t l = 0; why == nullptr && l < blob_bytes.size(); ++l)
            if (role_bytes[3 * l] + role_bytes[3 * l + 1] + role_bytes[3 * l + 2] != blob_bytes[l])
                why = "the role sizes do not add up to the expert blob";
        for (int k = 0; why == nullptr && k < 2; ++k)
            if (plan.cores[k].empty()) why = "a slice has no core";
            else if (plan.nodes[k] < 0 || plan.nodes[k] >= 64) why = "a node id is out of range";
        if (why != nullptr) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: %s; the complement is placed by "
                                 "first touch as usual (the split runs with remote reads)\n", why);
            return;
        }
        for (int k = 0; k < 2; ++k) {
            nodes[k] = plan.nodes[k];
            core[k] = plan.cores[k].front();
            std::vector<std::pair<uint64_t, uint64_t>> all;
            for (size_t i = 0; i < offsets.size(); ++i) {
                if (offsets[i] == detail::kNoCacheComplement) continue;
                const size_t l = i / (size_t) n_expert;
                for (const auto& r : detail::numa_slice_ranges(offsets[i], &role_bytes[3 * l], k))
                    if (r.second > r.first) all.push_back(r);
            }
            std::sort(all.begin(), all.end());
            for (const auto& r : all) {
                if (!ranges[k].empty() && r.first <= ranges[k].back().second)
                    ranges[k].back().second = std::max(ranges[k].back().second, r.second);
                else ranges[k].push_back(r);
            }
            for (const auto& r : ranges[k]) slice_bytes[k] += r.second - r.first;
        }
        place = true;
        t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FileExpertSource: NUMA placement of the complement: slice 0 -> node %d (%.2f GiB, toucher "
                             "CPU %d), slice 1 -> node %d (%.2f GiB, toucher CPU %d), 4 KiB pages; free before: %s\n",
                     nodes[0], (double) slice_bytes[0] / 1073741824.0, core[0], nodes[1],
                     (double) slice_bytes[1] / 1073741824.0, core[1], free_text(free_before).c_str());
    }

    void touch_step(uint8_t* arena, uint64_t lo, uint64_t hi) {

        auto touch = [&](int k) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(core[k], &set);
            if (sched_setaffinity(0, sizeof set, &set) != 0) pin_failed = true;
            const auto& rs = ranges[k];
            auto it = std::partition_point(rs.begin(), rs.end(), [&](const auto& r) { return r.second <= lo; });
            for (; it != rs.end() && it->first < hi; ++it)
                for (uint64_t at = std::max(it->first, lo); at < std::min(it->second, hi); at += 4096)
                    ((volatile uint8_t*) arena)[at] = 0;
        };

        std::thread a(touch, 0), b(touch, 1);
        a.join();
        b.join();
        size_t c[2] = {0, 0};
        for (uint64_t at = lo; at < hi; at += 4096) {
            bool covered = false;
            for (int k = 0; k < 2; ++k) {
                while (c[k] < ranges[k].size() && ranges[k][c[k]].second <= at) ++c[k];
                covered = covered || (c[k] < ranges[k].size() && ranges[k][c[k]].first <= at);
            }
            if (!covered) ((volatile uint8_t*) arena)[at] = 0;
        }
    }

    void check_room(uint64_t reserve_share) const {
        for (int k = 0; k < 2; ++k) {
            const uint64_t room = (size_t) nodes[k] < free_after.size() ? free_after[(size_t) nodes[k]] : 0;
            if (room < slice_bytes[k] + reserve_share)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement at risk: node %d has %.2f GiB free for its "
                                     "%.2f GiB slice plus %.2f GiB of reserve\n",
                             nodes[k], (double) room / 1073741824.0, (double) slice_bytes[k] / 1073741824.0,
                             (double) reserve_share / 1073741824.0);
        }
    }

    void report(const uint8_t* arena, uint64_t got, uint64_t registered, uint64_t bytes, const char* stop) const {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t on_node[2] = {0, 0}, sampled[2] = {0, 0}, per_node[2][64] = {}, absent[2] = {0, 0};
        constexpr int kNotSampled = -100000;
        int sys_errno[2] = {0, 0};
        size_t batches[2] = {0, 0}, failed[2] = {0, 0};
        std::vector<void*> pages;
        std::vector<int> status;
        for (int k = 0; k < 2; ++k) {
            uint64_t n = 0;
            pages.clear();
            for (const auto& r : ranges[k])
                for (uint64_t at = r.first; at < r.second; at += 4096, ++n)
                    if (n % 64 == 0) pages.push_back((void*) (arena + at));
            status.assign(pages.size(), -1);
            for (size_t b = 0; b < pages.size(); b += 4096) {
                const size_t cnt = std::min<size_t>(4096, pages.size() - b);
                ++batches[k];
                if (syscall(SYS_move_pages, 0, (unsigned long) cnt, pages.data() + b, nullptr, status.data() + b, 0) != 0) {
                    if (sys_errno[k] == 0) sys_errno[k] = errno;
                    ++failed[k];
                    for (size_t i = b; i < b + cnt; ++i) status[i] = kNotSampled;
                }
            }
            for (int s : status) {
                if (s == kNotSampled) continue;
                ++sampled[k];
                if (s >= 0 && s < 64) ++per_node[k][s];
                else ++absent[k];
            }
            on_node[k] = nodes[k] >= 0 && nodes[k] < 64 ? per_node[k][nodes[k]] : 0;
        }
        double share[2];
        for (int k = 0; k < 2; ++k) share[k] = sampled[k] > 0 ? 100.0 * (double) on_node[k] / (double) sampled[k] : 0.0;
        char what[2][96];
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) std::snprintf(what[k], sizeof what[k], "not verified");
            else std::snprintf(what[k], sizeof what[k], "%.2f GiB (%.1f %% of its slices)",
                               share[k] / 100.0 * (double) slice_bytes[k] / 1073741824.0, share[k]);
        }
        std::fprintf(stderr, "FileExpertSource: NUMA placement: node %d %s, node %d %s; free before: %s; after the drop: %s; "
                             "pages taken and page-locked in %.1f s since the placement started\n",
                     nodes[0], what[0], nodes[1], what[1], free_text(free_before).c_str(), free_text(free_after).c_str(), secs);
        if (got < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the paced loop stopped at %.2f of %.2f "
                                 "GiB (%s); the rest is first-touched by unpinned copy threads (memory not placed on its node: the split runs with remote reads)\n",
                         (double) got / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        else if (registered < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: only %.2f of %.2f GiB page-locked (%s); "
                                 "the unregistered pages can be migrated by NUMA balancing (memory not placed on its node: the split runs with remote reads)\n",
                         (double) registered / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        if (pin_failed)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: a toucher could not be pinned to its core\n");
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) {
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement could not be verified: move_pages failed "
                                     "(errno %d: %s) for slice %d (node %d)\n", sys_errno[k], std::strerror(sys_errno[k]), k, nodes[k]);
                continue;
            }
            if (failed[k] > 0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: move_pages failed (errno %d: %s) for %zu of %zu "
                                     "batches of slice %d; judged on the other samples\n", sys_errno[k],
                             std::strerror(sys_errno[k]), failed[k], batches[k], k);
            if (share[k] < 95.0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: slice %d has %.1f %% of its pages "
                                     "on node %d (< 95 %%; of %llu sampled: node %d %llu, node %d %llu, not present %llu)\n",
                             k, share[k], nodes[k], (unsigned long long) sampled[k], nodes[0],
                             (unsigned long long) per_node[k][nodes[0]], nodes[1], (unsigned long long) per_node[k][nodes[1]],
                             (unsigned long long) absent[k]);
        }
    }
};
#endif


}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = layer_blob_bytes_[(size_t) layer];
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
#if defined(_WIN32)

    {
        uint64_t before = 0, after = 0;
        const bool read_before = detail::available_memory_bytes(before);
        (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
        if (read_before && detail::available_memory_bytes(after))
            std::fprintf(stderr, "FileExpertSource: available RAM %.2f GiB, %.2f GiB after the mapped experts left the "
                                 "process working set (#467)\n",
                         (double) before / 1073741824.0, (double) after / 1073741824.0);
    }
#endif
    const bool what_fits = budget_bytes == kResidentWhatFits;
    int64_t budget_lent = 0, budget_lendable = 0;
    uint64_t budget_physical = 0;
    uint64_t budget_commit = std::numeric_limits<uint64_t>::max();
    if (budget_bytes > 0) {

        uint64_t physical = 0;
        if (!detail::available_memory_bytes(physical, &budget_commit)) {
            err = "FileExpertSource: cannot determine available memory for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t available = std::min(physical, budget_commit);
        const char* limit = budget_commit < physical ? "commit" : "RAM";
        const uint64_t clamped = detail::clamp_resident_budget(budget_bytes, physical, budget_commit, headroom_bytes);
        if (budget_bytes > clamped) {

            if (what_fits)
                std::fprintf(stderr, "FileExpertSource: room for the complement: %.2f GiB (%.2f GiB available %s "
                                     "minus %.0f GiB headroom and a 0.25 GiB margin)\n",
                             (double) clamped / 1073741824.0, (double) available / 1073741824.0, limit,
                             (double) headroom_bytes / 1073741824.0);
            else
                std::fprintf(stderr, "FileExpertSource: --resident-budget-gib %.2f exceeds available %s "
                                     "(%.2f GiB minus %.0f GiB headroom and a 0.25 GiB margin): %.2f GiB\n",
                             (double) budget_bytes / 1073741824.0, limit, (double) available / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0, (double) clamped / 1073741824.0);
            budget_bytes = clamped;
        }
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                if (b > budget_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if (what_fits && held == 0) {
            err = "FileExpertSource: available memory cannot hold any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);

        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pair_slot[a] > pair_slot[b]; });
            const uint64_t at0 = at;
            for (size_t i : order) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                const uint64_t b = layer_blob_bytes_[(size_t) pr.first];
                if (b > budget_bytes - at) break;
                if (ranked[idx] != kNoComplement) continue;
                ranked[idx] = at;
                at += b;
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots keep their experts "
                                 "in RAM too (%.2f GiB of the budget's remaining %.2f GiB)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) (budget_bytes - at0) / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {

        uint64_t physical = budget_physical;
        uint64_t commit = budget_commit;
        if (physical == 0 && !detail::available_memory_bytes(physical, &commit)) {
            err = "FileExpertSource: cannot determine available memory for the resident-memory safety check";
            return false;
        }
        const uint64_t available = std::min(physical, commit);
        budget = available > headroom_bytes ? available - headroom_bytes : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available %s (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, commit < physical ? "commit" : "RAM",
                          (double) available / 1073741824.0, (double) headroom_bytes / 1073741824.0);
            err = message;
#if defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += detail::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }

    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = detail::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_blob_bytes_, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_lend_regions_.empty()) {
        if (budget == std::numeric_limits<uint64_t>::max()) {
            uint64_t physical = budget_physical, commit = budget_commit;
            if (physical == 0 && !detail::available_memory_bytes(physical, &commit)) {
                err = "FileExpertSource: cannot determine available memory for the stage lend regions";
                return false;
            }
            const uint64_t available = std::min(physical, commit);
            budget = available > headroom_bytes ? available - headroom_bytes : 0;
        }
        uint64_t cap = budget;
        if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
        const uint64_t before = bytes;
        stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, layer_blob_bytes_, offsets, bytes, cap,
                                                       stage_lend_regions_, err);
        if (stage_lent < 0) return false;
        stage_lent_bytes = bytes - before;
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    bool paced = false;
    uint64_t locked = 0;
    uint64_t partial_pin = 0;
    uint64_t lock_off = 0;
    std::string note;
#if defined(__linux__)
    NumaComplementPlacement numa;
#endif
    auto release = [&]() {
        if (arena == nullptr) return;
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (partial_pin > 0) (void) cudaHostUnregister(arena);
            if (locked > 0) hero::platform::unlock_resident((uint8_t*) arena + lock_off, locked);
            std::free(arena);
        }
        arena = nullptr;
    };
#if defined(__linux__)

    auto drop_file_cache = [&]() {
        auto drop = [](const uint8_t* at, uint64_t len, int fd) {
            if (at != nullptr && len > 0) (void) madvise((void*) at, (size_t) len, MADV_DONTNEED);
            if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        };
        if (maps_.empty()) drop(base_, mapped_bytes_, fd_);
        else for (const Map& m : maps_) drop(m.closed ? nullptr : m.base, m.bytes, m.fd);

        for (const std::string& p : extra_drop_files_) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(fd);
            }
        }
    };
#endif
    if (bytes > 0) {
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        log_complement_memory("before complement allocation", bytes);
        std::fflush(stderr);

        const uint64_t pace_reserve = [&] {
            const char* v = std::getenv("HERO_PIN_RESERVE_GIB");
            return v != nullptr && std::atof(v) > 0 ? (uint64_t) (std::atof(v) * 1073741824.0)
                                                     : std::max<uint64_t>(headroom_bytes, 2ull << 30);
        }();
#if defined(__linux__)
        if (pin) {
            static const int guard = [] {
                const char* v = std::getenv("HERO_PIN_GUARD");
                return v == nullptr ? 1 : std::atoi(v);
            }();
            uint64_t free_now = 0;
            numa.init(offsets, n_expert_, layer_blob_bytes_, role_bytes_);
            if (numa.place) {

                drop_file_cache();
                numa.free_after = NumaComplementPlacement::node_free();
                std::fprintf(stderr, "FileExpertSource: NUMA placement: the model files' cached pages were released; "
                                     "free after the drop: %s\n",
                             NumaComplementPlacement::free_text(numa.free_after).c_str());

                numa.check_room(pace_reserve / 2);
                if (guard == 0)
                    std::fprintf(stderr, "FileExpertSource: HERO_PIN_GUARD=0 overridden: NUMA placement needs the "
                                         "paced path\n");
            }
            if (guard == 2 || numa.place) {
                paced = true;
                std::fprintf(stderr, "FileExpertSource: %s: page-locking the complement in steps\n",
                             guard == 2 ? "HERO_PIN_GUARD=2" : "HERO_NUMA_SPLIT");
            } else if (guard != 0 && free_memory_bytes(free_now) &&
                       detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve)) {
                drop_file_cache();
                const uint64_t before = free_now;
                if (free_memory_bytes(free_now))
                    std::fprintf(stderr, "FileExpertSource: %.2f GiB really free for a %.2f GiB page-locked complement; "
                                         "the model files' cached pages were released: %.2f GiB free\n",
                                 (double) before / 1073741824.0, (double) bytes / 1073741824.0,
                                 (double) free_now / 1073741824.0);
                paced = detail::pin_depends_on_reclaim(free_now, bytes, pace_reserve);
                if (paced)
                    std::fprintf(stderr, "FileExpertSource: the rest comes from reclaimed cache of other files: "
                                         "page-locking it in steps, as far as the RAM allows (#1250)\n");
            }
        } else if (hero::kernels::cpu::active_numa_split().on && !hero::kernels::cpu::active_numa_split().test) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the complement is not page-locked, "
                                 "nothing placed\n");
        }
#endif
        if (pin && !paced) {
            const cudaError_t allocated = cudaHostAlloc(&arena, (size_t) bytes,
                                                         cudaHostAllocMapped | cudaHostAllocPortable);
            if (allocated == cudaSuccess) {
                void* alias = nullptr;
                const cudaError_t aliased = cudaHostGetDevicePointer(&alias, arena, 0);
                if (aliased == cudaSuccess && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = "page-locked and mapped";
                } else {
                    note = std::string("no device alias (") + cudaGetErrorString(aliased) + ")";
                    (void) cudaGetLastError();
                    (void) cudaFreeHost(arena);
                    arena = nullptr;
                }
            } else {

                note = std::string("page-locking refused (") + cudaGetErrorString(allocated) + ")";
                (void) cudaGetLastError();
                arena = nullptr;
            }
        }
        if (arena == nullptr) {
            if (!note.empty()) {
                std::fprintf(stderr, "FileExpertSource: %s; trying pageable memory\n", note.c_str());
                log_complement_memory("before pageable allocation", bytes);
                std::fflush(stderr);
            }
            errno = 0;
            if (paced) {
#if !defined(_WIN32)
                void* aligned = nullptr;
                const uint64_t page = 4096;
                if (posix_memalign(&aligned, (size_t) page, (size_t) ((bytes + page - 1) / page * page)) == 0) arena = aligned;
#endif
#if defined(__linux__)

                if (arena != nullptr && numa.place) {
                    if (madvise(arena, (size_t) ((bytes + page - 1) / page * page), MADV_NOHUGEPAGE) != 0)
                        std::fprintf(stderr, "FileExpertSource: WARNING: madvise(MADV_NOHUGEPAGE) on the complement "
                                             "failed (errno %d)\n", errno);
                }
#endif
            } else {
                arena = std::malloc((size_t) bytes);
            }
            if (arena == nullptr) {
                const int allocation_errno = errno;
                err = "FileExpertSource: pageable resident complement allocation failed (malloc errno " +
                      std::to_string(allocation_errno) + ": " + std::strerror(allocation_errno) + ")";
                if (!note.empty()) err += "; " + note;
                log_complement_memory("after pageable allocation failure", bytes);
                return false;
            }
            if (pin) {

                static const bool partial_on = [] {
                    const char* v = std::getenv("HERO_PARTIAL_PIN");
                    return v != nullptr && std::atoi(v) != 0;
                }();

                static const uint64_t pin_cap = [] {
                    const char* v = std::getenv("HERO_PARTIAL_PIN_GIB");
                    return (uint64_t) ((v != nullptr && std::atof(v) > 0 ? std::atof(v) : 24.0) * 1073741824.0);
                }();
                if (paced) {

                    constexpr uint64_t kStep = 1ull << 30, kPage = 4096;
                    uint64_t got = 0;
                    const char* stop = nullptr;
                    while (got < bytes) {
                        const uint64_t step = std::min<uint64_t>(kStep, bytes - got);
                        uint64_t avail_now = 0;
                        if (!detail::available_memory_bytes(avail_now) || !detail::pin_step_fits(avail_now, step, pace_reserve)) {
                            stop = "the RAM left would fall under the reserve";
                            break;
                        }
#if defined(__linux__)
                        if (numa.place) numa.touch_step((uint8_t*) arena, got, got + step);
                        else
#endif
                            for (uint64_t at = got; at < got + step; at += kPage) ((volatile uint8_t*) arena)[at] = 0;
                        got += step;
                    }

                    uint64_t w = got;
                    for (size_t i = 0; i < offsets.size() && w < bytes; ++i) {
                        if (offsets[i] == kNoComplement) continue;
                        const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                        if (offsets[i] < got && offsets[i] + b > got) { w = offsets[i]; break; }
                    }
                    if (w > 0) {
                        if (cudaHostRegister(arena, (size_t) w, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                            cudaSuccess) {
                            void* alias = nullptr;
                            if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                device = (const uint8_t*) alias;
                                partial_pin = w;
                            } else {
                                (void) cudaGetLastError();
                                (void) cudaHostUnregister(arena);
                                if (stop == nullptr) stop = "no device alias";
                            }
                        } else {
                            (void) cudaGetLastError();
                            if (stop == nullptr) stop = "the driver refused to page-lock it";
                        }
                    }
                    lock_off = partial_pin;
                    char msg[240];
                    if (stop != nullptr)
                        std::snprintf(msg, sizeof msg, "WARNING: only %.2f of %.2f GiB could be page-locked (%s); the rest is "
                                      "resident but pageable, so its copies to the GPU go through the CPU (#1250)",
                                      (double) partial_pin / 1073741824.0, (double) bytes / 1073741824.0, stop);
                    else
                        std::snprintf(msg, sizeof msg, "%.2f GiB page-locked after taking the pages in steps",
                                      (double) partial_pin / 1073741824.0);
                    note += std::string(note.empty() ? "" : "; ") + msg;
                    if (stop != nullptr) std::fprintf(stderr, "FileExpertSource: %s\n", msg);
#if defined(__linux__)

                    if (numa.place) numa.report((const uint8_t*) arena, got, partial_pin, bytes, stop);
#endif
                } else if (budget_bytes > 0 && partial_on) {
                    const uint64_t step = 2ull << 30;
                    for (uint64_t want = std::min(bytes, pin_cap); want >= step; want = want > step ? want - step : 0) {

                        uint64_t w = want;
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (offsets[i] == kNoComplement) continue;
                            const uint64_t b = layer_blob_bytes_[i / (size_t) n_expert_];
                            if (offsets[i] < want && offsets[i] + b > want) { w = offsets[i]; break; }
                        }
                        if (w == 0) break;
                        if (cudaHostRegister(arena, (size_t) w, cudaHostRegisterMapped | cudaHostRegisterPortable) ==
                            cudaSuccess) {
                            void* alias = nullptr;
                            if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                                device = (const uint8_t*) alias;
                                partial_pin = w;
                            } else {
                                (void) cudaGetLastError();
                                (void) cudaHostUnregister(arena);
                            }
                            break;
                        }
                        (void) cudaGetLastError();
                        if (want <= step) break;
                    }
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "%.2f GiB of it registered for the GPU (the hottest)",
                                  (double) partial_pin / 1073741824.0);
                    note += std::string("; ") + msg;
                }
                if (!paced) lock_off = partial_pin;

                const hero::platform::LockResult lr =
                    lock_off < bytes ? hero::platform::lock_resident((uint8_t*) arena + lock_off, bytes - lock_off)
                                     : hero::platform::LockResult{true, 0, ""};
                locked = lr.locked_bytes;
                note += (note.empty() ? "" : "; ") + lr.note;
            }
        }
        host = (const uint8_t*) arena;
    }

#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    std::atomic<int64_t> next_layer{0}, layers_done{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    auto worker = [&]() {
        for (;;) {
            const int64_t layer = next_layer.fetch_add(1);
            if (layer >= n_layers_ || failed.load()) return;
            const uint64_t blob_bytes = layer_blob_bytes_[(size_t) layer];
            std::vector<Fill> batch;
            auto flush = [&]() {
                if (batch.empty()) return true;
                bool ok = read_direct(batch.data(), batch.size());
                for (size_t i = 0; !ok && i < batch.size(); ++i)
                    if (!copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                copied.fetch_add(blob_bytes * (uint64_t) batch.size());
                batch.clear();
                return true;
            };
            if (direct_.empty()) {
                std::vector<std::pair<int32_t, int32_t>> ahead;
                for (int64_t expert = 0; expert < n_expert_; ++expert)
                    if (offsets[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != kNoComplement)
                        ahead.emplace_back((int32_t) layer, (int32_t) expert);
                (void) advise_pairs(ahead.data(), (int64_t) ahead.size());
            }
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t offset = offsets[index];
                if (offset == kNoComplement) continue;
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                uint8_t* dst = (uint8_t*) host + (size_t) offset;
                if (!direct_.empty()) {
                    batch.push_back({0, layer, expert, dst});
                    if (batch.size() == 32 && !flush()) {
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                if (!copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                copied.fetch_add(blob_bytes);
            }
            if (!flush()) {
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
#if !defined(_WIN32)
            if (role_ptr_.empty()) {
            const uint64_t layer_offset = layer_offsets_[(size_t) layer];
            const uint64_t layer_bytes = blob_bytes * (uint64_t) n_expert_;
            const uint64_t layer_end = layer_offset + layer_bytes;
            const uint64_t page = (uint64_t) page_size;
            const uint64_t advice_start = layer_offset - layer_offset % page;
            const uint64_t end_remainder = layer_end % page;
            const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
            const uint64_t advice_end = extra > mapped_bytes_ - layer_end ? mapped_bytes_ : layer_end + extra;
            if (advice_end > advice_start &&
                madvise((void*) (base_ + (size_t) advice_start), (size_t) (advice_end - advice_start), MADV_DONTNEED) != 0) {
                fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                return;
            }
#if !defined(__APPLE__)
            if (posix_fadvise(fd_, (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                return;
            }
#endif
            }
#endif
            const int64_t done = layers_done.fetch_add(1) + 1;
            if (done % 8 == 0 || done == n_layers_)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers_, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers_));
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    std::fflush(stderr);
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }
#if defined(_WIN32)

    if (maps_.empty() && !unmapped_) (void) VirtualUnlock((LPVOID) base_, (SIZE_T) mapped_bytes_);
    for (const Map& m : maps_) if (!m.closed) (void) VirtualUnlock((LPVOID) m.base, (SIZE_T) m.bytes);
#endif
    if (std::getenv("HERO_VERIFY_COMPLEMENT") != nullptr && host != nullptr && bytes > 0) {

        constexpr uint64_t kPiece = 1ull << 30;
        const size_t pieces = (size_t) ((bytes + kPiece - 1) / kPiece);
        std::vector<uint64_t> ph(pieces, 0);
        std::atomic<size_t> next_piece{0};
        auto hash_work = [&] {
            for (size_t i; (i = next_piece.fetch_add(1)) < pieces;)
                ph[i] = fnv1a64(host + (size_t) (i * kPiece), std::min<uint64_t>(kPiece, bytes - i * kPiece));
        };
        std::vector<std::thread> hth;
        for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
        hash_work();
        for (auto& t : hth) t.join();
        uint64_t h = fnv1a64((const uint8_t*) offsets.data(), (uint64_t) (offsets.size() * sizeof(uint64_t)));
        h = fnv1a64((const uint8_t*) ph.data(), (uint64_t) (ph.size() * sizeof(uint64_t)), h);
        std::fprintf(stderr, "FileExpertSource: cache complement checksum %016llx (%.2f GiB, its offsets included)\n",
                     (unsigned long long) h, (double) bytes / 1073741824.0);
    }

    complement_arena_ = arena;
    complement_host_ = host;
    complement_device_ = device;
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = (pinned_ok || partial_pin > 0) && bytes > 0;
    complement_pin_limit_ = pinned_ok ? bytes : partial_pin;
    complement_registered_ = !pinned_ok && partial_pin > 0;

    complement_partial_ = complement_registered_ && !(paced && partial_pin >= bytes);
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
    complement_lent_slots_ = lend ? n_slots - keep_from : budget_lent;
    complement_lent_slots_ += stage_lent;
    complement_ready_ = true;
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s\n",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) (lend ? n_slots - keep_from : budget_lent), (long long) lendable_all,
                     (lend ? n_slots - keep_from : budget_lent) < lendable_all
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && (lend ? n_slots - keep_from : budget_lent) < lendable_all) {

        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) (lend ? n_slots - keep_from : budget_lent);
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts from the pack "
                             "during a long prompt; expect a slower prompt read on 50K+ token prompts (one measurement: 18%% uncovered "
                             "cost 26%%). %s and restart; the line above should read N of N.\n", missing, lendable,
                     100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM or lower HERO_RESIDENT_HEADROOM_GIB (now the RAM left free at start)"
                          : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep "
                             "their experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    return true;
}

}
