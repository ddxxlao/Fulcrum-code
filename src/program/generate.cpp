#include "hero/program/options.hpp"
#include "fulcrum/generation.hpp"
#include "fulcrum/calibration.hpp"
#include "hero/core/timeline_dispatch.hpp"
#include "hero/core/logit_bias.hpp"

#include "hero/platform/memory.hpp"
#include "hero/core/adapt_async_default.hpp"
#include "hero/core/arch_defaults.hpp"
#include "hero/core/nv_defaults.hpp"
#include "hero/kernels/gfx_arch.hpp"
#include "hero/core/batch_telemetry.hpp"
#include "hero/core/dma_batch.hpp"
#include "hero/core/device.hpp"
#include "hero/core/remote_expert_opt.hpp"
#include "hero/core/expert_cache.hpp"
#include "hero/core/expert_nibble.hpp"
#include "hero/core/conversation_snapshot.hpp"
#include "hero/core/conversation_file.hpp"
#include "hero/core/session_save_reclaim.hpp"
#include "hero/core/conversation_memory.hpp"
#include "hero/core/ple_residency.hpp"
#include "hero/core/defaults_026.hpp"
#include "hero/core/coupled_draft.hpp"
#include "hero/core/expert_source.hpp"
#include "hero/core/foresight_swap.hpp"
#include "hero/core/pinned.hpp"
#include "hero/core/pin_budget.hpp"
#include "hero/core/uma_cache.hpp"
#include "hero/core/remote_experts.hpp"
#include "hero/core/on_device.hpp"
#include "hero/core/peer_experts.hpp"
#include "hero/core/layer.hpp"
#include "hero/core/layout.hpp"
#include "hero/core/session.hpp"
#include "hero/core/weights.hpp"
#include "hero/kernels/gfx_arch.hpp"
#include "hero/kernels/cpu/expert.hpp"
#include "hero/kernels/cpu/pool.hpp"
#include "hero/platform/aux_cpus.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include "hero/kernels/cpu/hadamard.hpp"
#include "hero/kernels/ngram.hpp"
#include "hero/kernels/iq_kernels.hpp"
#include "hero/kernels/s2_expert_grouped.hpp"
#include "hero/kernels/sampler.hpp"
#include "hero/kernels/verify_kernels.hpp"
#include "hero/kernels/elementwise.hpp"
#include "hero/kernels/shared_expert.hpp"
#include "hero/kernels/native_moe.hpp"
#include "hero/kernels/native_gdn.hpp"
#include "hero/kernels/native_router.hpp"
#include "hero/kernels/native_qsa.hpp"
#include "hero/kernels/native_qsa_indexer.hpp"
#include "hero/kernels/native_rope.hpp"
#include "hero/kernels/mrope.hpp"
#include "hero/kernels/kv_q4.hpp"
#include "hero/kernels/qsa.hpp"
#include "hero/core/native_head.hpp"
#include "hero/core/verify.hpp"
#include "hero/core/mtp.hpp"
#include "hero/core/gated_proposal.hpp"
#if defined(HERO_HAVE_DFLASH2)
#include "hero/core/dflash2.hpp"
#include "hero/core/draft_cap.hpp"
#endif
#include "hero/prefill/kva.hpp"
#include "hero/prefill/kva_floor.hpp"
#include "hero/prefill/prefill.hpp"
#if defined(HERO_PREFILL_MMQ)
#include "hero/prefill/moe_mmq.hpp"
#endif
#include "hero/core/native_dense.hpp"
#include "hero/program/adapt_decay.hpp"
#include "hero/program/batch_read.hpp"
#include "hero/program/logits_selection.hpp"
#include "hero/program/conv_cache.hpp"
#include "hero/program/split_rules.hpp"
#include "hero/program/stage_reserve.hpp"
#include "hero/program/gpu_report.hpp"
#include "hero/prefill/share_rules.hpp"
#include "hero/platform/host_limits.hpp"
#include "hero/program/split_ring.hpp"
#include "hero/program/prefill_plan.hpp"
#include "hero/program/draft_kv_plan.hpp"
#include "hero/program/message_boundary.hpp"
#include "hero/spec/draft_policy.hpp"
#include "hero/spec/draft_source.hpp"
#include "hero/spec/suffix_drafter.hpp"
#include "hero/spec/spec_start.hpp"
#include "hero/program/batch_groups.hpp"
#include "hero/kernels/cvec.hpp"
#include "hero/core/progress.hpp"
#include "hero/core/device.hpp"
#include "hero/core/emulate.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "hero/artifact/gguf_reader.hpp"
#include "hero/core/family_layout.hpp"
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#if !defined(__APPLE__)
#include <sys/sysmacros.h>
#endif
#endif

#include <cuda_runtime.h>
#if defined(HERO_GPU_METAL)
namespace hero::metal_engine { void set_model_shard(const char* shard1); }
#endif

#include <array>
#include <chrono>
#include <algorithm>
#include <memory>
#include <iostream>
#include <functional>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <exception>
#include <stdexcept>
#include <string>
#include <set>
#include <vector>

static void emit_lp_line(const hero::core::Verifier& ver, int t, int32_t token, int k,
                         const std::vector<int32_t>& allowed) {
    if (k < 0) return;
    static std::vector<float> row;
    row.resize((size_t) ver.vocab());
    if (!ver.copy_logits(t, row.data()) || token < 0 || (size_t) token >= row.size()) {
        std::printf("LP nan\n");
        return;
    }
    float mx = -INFINITY;
    for (const float v : row) mx = std::max(mx, v);
    double se = 0.0;
    for (const float v : row) se += std::exp((double) v - (double) mx);
    const double lse = (double) mx + std::log(se);
    std::printf("LP %.6f", (double) row[(size_t) token] - lse);
    if (!allowed.empty()) {

        for (const int32_t id : allowed) {
            if (id == token || id < 0 || (int64_t) id >= ver.vocab()) continue;
            std::printf(" %d:%.6f", (int) id, (double) row[(size_t) id] - lse);
        }
        std::printf("\n");
        return;
    }
    if (k > 0) {
        static std::vector<int32_t> ord;
        ord.resize(row.size());
        for (size_t v = 0; v < row.size(); ++v) ord[v] = (int32_t) v;
        const int kk = std::min<int>(k, (int) row.size());
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int32_t a, int32_t b) { return row[(size_t) a] > row[(size_t) b]; });
        for (int j = 0; j < kk; ++j)
            std::printf(" %d:%.6f", ord[(size_t) j], (double) row[(size_t) ord[(size_t) j]] - lse);
    }
    std::printf("\n");
}

namespace {
namespace nib = hero::core::nibble;

bool under_wddm() {
#ifdef _WIN32
    return true;
#else
    static const bool dxg = std::filesystem::exists("/dev/dxg");
    return dxg;
#endif
}

std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

bool pipe_byield_nodrain_env() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_PIPE_BYIELD_NODRAIN");
        return v && v[0] != '0';
    }();
    return on;
}

bool admit_merge_first_env() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_ADMIT_MERGE_FIRST");
        return v && v[0] != '0';
    }();
    return on;
}

bool park_async_env() {
    static const bool on = [] { const char* v = std::getenv("HERO_PARK_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool ckpt_pool_env() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_CKPT_POOL");
        return v && v[0] != '0';
    }();
    return on;
}

size_t ckpt_pool_ready_env() {
    static const size_t n = [] {
        const char* v = std::getenv("HERO_CKPT_POOL_READY");
        const long k = v ? std::atol(v) : 0;
        return k >= 1 ? (size_t) std::min(16L, k) : (size_t) 0;
    }();
    return n;
}

size_t ckpt_pool_cap_env() { return std::max<size_t>(2, ckpt_pool_ready_env()); }

bool ckpt_threads_env() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_CKPT_THREADS");
        return v && v[0] != '0';
    }();
    return on;
}

bool slot_ckpt_move_env() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_SLOT_CKPT_MOVE");
        return v && v[0] != '0';
    }();
    return on;
}

bool slot_copy_batchsync_env() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_SLOT_COPY_BATCHSYNC");
        return v && v[0] != '0';
    }();
    return on;
}

bool pin_blobs_on() {
#if (defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)) && !defined(_WIN32)
    static const bool on = std::getenv("HERO_ARENA_MMAP") && std::getenv("HERO_ARENA_MMAP")[0] == '1';
    return on;
#else
    return false;
#endif
}

cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st) {
#if defined(HERO_USE_HIP)
    static const bool kernel = [] {
        const char* e = std::getenv("HERO_HIP_ADAPT_KERNEL_COPY");
        const bool on = e != nullptr && e[0] == '1';
        if (on) std::fprintf(stderr, "hero: HERO_HIP_ADAPT_KERNEL_COPY=1: adaptive swaps copy with a kernel, not SDMA (#884)\n");
        return on;
    }();
    if (kernel && bytes % 16 == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        void* dsrc = nullptr;
        if (cudaHostGetDevicePointer(&dsrc, const_cast<void*>(src), 0) == cudaSuccess && dsrc != nullptr) {
            hero::kernels::copy_from_mapped((float*) dst, (const float*) dsrc, (int64_t) (bytes / 4), (void*) st);
            return cudaGetLastError();
        }
        (void) cudaGetLastError();
    }
#endif
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st);
}
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) {
    int failed = 0;
#if (defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)) && !defined(_WIN32)
    if (!pin_blobs_on() || r.empty()) return 0;
    for (auto& [a, e] : r) { a &= ~(uintptr_t) 4095; e = (e + 4095) & ~(uintptr_t) 4095; }
    std::sort(r.begin(), r.end());
    size_t k = 0;
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i].first <= r[k].second) r[k].second = std::max(r[k].second, r[i].second);
        else r[++k] = r[i];
    }
    r.resize(k + 1);
    for (const auto& [a, e] : r) {
        if (cudaHostRegister((void*) a, (size_t) (e - a), cudaHostRegisterReadOnly | cudaHostRegisterPortable) ==
            cudaSuccess)
            live.push_back((void*) a);
        else {
            (void) cudaGetLastError();
            ++failed;
        }
    }
#else
    (void) r; (void) live;
#endif
    return failed;
}
void unpin_blobs(std::vector<void*>& v) {
    for (void* p : v) (void) cudaHostUnregister(p);
    (void) cudaGetLastError();
    v.clear();
}

void rss_probe(const char* where) {
    static const bool on = std::getenv("HERO_RSS_TRACE") != nullptr;
    if (!on) return;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "RssFile:", 8) == 0) { kb = std::atoll(line + 8); break; }
    std::fclose(f);
    std::fprintf(stderr, "hero rss: %s: RssFile %.2f GiB\n", where, (double) kb / (1024.0 * 1024.0));
    std::fflush(stderr);
}

bool refill_blocking() {
    static const bool v = std::getenv("HERO_REFILL_BLOCKING") != nullptr;
    return v;
}

using Clock = std::chrono::steady_clock;

static const char* pipe_dbg_env(const char* name) {
    static const bool on = [] { const char* v = std::getenv("HERO_PIPELINE_DEBUG"); return v != nullptr && v[0] != 0 && v[0] != '0'; }();
    return on ? std::getenv(name) : nullptr;
}

struct SwapHome {
    hero::core::ExpertCache* cache;
    cudaStream_t stream;
    int dev;
};
template <class Swap, class Locate>
bool resident_stage_swaps(hero::core::FileExpertSource& src, const std::vector<int32_t>& host_res,
                          int64_t n_expert, std::vector<Swap>& swaps, Locate locate) {
    if (!src.complement_ready() || swaps.empty()) return true;
    struct Staged { int32_t layer, in, out; int64_t q; };
    std::vector<Staged> staged;
    std::vector<SwapHome> used;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        const SwapHome home = locate(s.layer);
        const hero::core::OnDevice on(home.dev);
        nib::guard_raw(s.layer, "the adaptive tier's copy back (resident_stage_swaps)");
        if (const cudaError_t e = cudaMemcpyAsync(src.exchange_buffer(q, s.layer), home.cache->device_slot(slot),
                            (size_t) hero::kernels::cpu::expert_layout().blob_bytes(s.layer), cudaMemcpyDeviceToHost,
                            home.stream); e != cudaSuccess) {
            std::fprintf(stderr, "hero: copy back of layer %d slot %d (device %d) failed: %s\n", (int) s.layer,
                         (int) slot, home.dev, cudaGetErrorString(e));
            return false;
        }
        bool seen = false;
        for (const SwapHome& u : used) seen = seen || u.stream == home.stream;
        if (!seen) used.push_back(home);
        staged.push_back({s.layer, s.in, s.out, q});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        for (const SwapHome& u : used) {
            const hero::core::OnDevice on(u.dev);
            if (const cudaError_t e = cudaStreamSynchronize(u.stream); e != cudaSuccess) {
                std::fprintf(stderr, "hero: copy back sync (device %d) failed: %s\n", u.dev, cudaGetErrorString(e));
                return false;
            }
        }
        for (const Staged& x : staged)
            if (!src.stage_exchange(x.layer, x.in, x.out, x.q)) {
                std::fprintf(stderr, "hero: stage_exchange refused layer %d in %d out %d\n", (int) x.layer,
                             (int) x.in, (int) x.out);
                return false;
            }
    }
    swaps.swap(kept);
    return true;
}

using hero::program::Options;
using hero::program::parse_i64_list;
using hero::program::usage;

int chain_tail(const hero::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

void extra_sources_reset() {
    for (auto& src : hero::spec::extra_draft_sources()) src->reset();
}
void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : hero::spec::extra_draft_sources()) src->append(t, n);
}

struct Drive {
    hero::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;

    std::FILE* routing = nullptr;
};

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    hero::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;

    if (t->routing != nullptr) {

        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= 48) {
            std::fprintf(stderr, "hero generate: the routing trace saw layer %d, outside 0..47\n", layer_idx);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, hero::kernels::cpu::NativeArithmetic arithmetic) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    hero::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out, arithmetic);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;

    if (t->routing != nullptr && layer >= 0 && layer < 48) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, hero::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, hero::kernels::cpu::NativeArithmetic::WindowInvariant);
}

struct SplitDrive {
    static constexpr int kMax = 8;
    Drive* base = nullptr;
    int n = 0;
    int64_t end[kMax] = {};
    hero::core::GpuPlanSink* plan[kMax] = {};
    const uint8_t* cache_base[kMax] = {};
    const uint64_t* cache_slot_off[kMax] = {};
    int pcie_num[kMax] = {};
};
void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, hero::kernels::cpu::NativeArithmetic arithmetic) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi_impl(s->base, x_f, ids, n_tok, k, out, layer, arithmetic);
}
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, hero::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, hero::kernels::cpu::NativeArithmetic::WindowInvariant);
}

struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;
    hero::core::WeightTable wt;
    hero::core::NativeDense dense;
    hero::core::NativeHead head;
    hero::core::SessionState ss;
    cudaStream_t stream = nullptr;
    hero::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;
    int32_t* d_res = nullptr;
    hero::core::Verifier ver;
    hero::core::Verifier ver_b;
    hero::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;
    int32_t* mrope = nullptr;
};

static std::string ram_note(const std::optional<hero::core::HostMemoryReading>& mem) {
    if (!mem) return "RAM telemetry unavailable";
    return std::to_string(mem->available >> 20) + " MiB available, source " + hero::core::memory_source_name(mem->source);
}

struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;
};
MemSample mem_sample() {
    MemSample m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PagefileUsage >> 20;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
#endif
    return m;
}

static uint64_t file_tier_activity() {
#if defined(__linux__)
    uint64_t total = 0;
    if (FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const char* p = std::strrchr(buf, ')');
        if (p != nullptr && n > 0) {

            unsigned long long majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %llu", &majflt) == 1) total += majflt;
        }
    }
    if (FILE* f = std::fopen("/proc/self/io", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "read_bytes: %llu", &v) == 1) total += v >> 20;
        }
        std::fclose(f);
    }
    return total;
#elif defined(_WIN32)

    uint64_t total = 0;
    IO_COUNTERS io{};
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) total += io.ReadTransferCount >> 20;
    PROCESS_MEMORY_COUNTERS pmc{};

    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) total += pmc.PageFaultCount >> 3;
    return total;
#else
    return 0;
#endif
}

std::string stage_text() {
    const hero::core::Progress& p = hero::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

#if !defined(_WIN32)

int on_rotational_disk(const std::string& path, std::string& dev) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return -1;
    char sys[64];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u", (unsigned) major(st.st_dev), (unsigned) minor(st.st_dev));
    std::error_code ec;
    std::filesystem::path p = std::filesystem::canonical(sys, ec);
    for (int up = 0; !ec && up < 2; ++up, p = p.parent_path()) {
        std::ifstream q(p / "queue" / "rotational");
        int r = -1;
        if (q >> r) {
            dev = p.filename().string();
            return r;
        }
    }
    return -1;
}

void disk_wait_threads(std::FILE* f) {
    std::map<std::string, int> where;
    int waiting = 0, threads = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
        std::ifstream w(e.path() / "wchan");
        std::string wc;
        std::getline(w, wc);
        ++where[wc.empty() || wc == "0" ? "?" : wc];
    }
    if (threads == 0) return;
    std::string list;
    for (const auto& [name, n] : where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", waiting, threads, list.c_str(),
                 waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (#605: --ple-io ram), or a drive too slow for the reads asked of it" : "");
}
#endif

double drive_read_gbps(const std::string& path, std::string& why) {
    if (const char* e = std::getenv("HERO_SSD_GBPS"); e != nullptr && std::atof(e) > 0.0) {
        why = "HERO_SSD_GBPS";
        return std::atof(e);
    }
#if !defined(_WIN32)
    std::string dev;
    const int rot = on_rotational_disk(path, dev);
    if (rot == 1) { why = dev + " is a rotational disk"; return 0.15; }
    if (rot == 0 && dev.rfind("nvme", 0) == 0) { why = dev + " is NVMe"; return 2.5; }
    if (rot == 0) { why = dev + " is a SATA-class SSD (assumed)"; return 0.45; }
#endif
    why = "assumed";
    return 1.5;
}

struct PlDiag {
    hero::core::Verifier* v[2][2] = {};
    std::atomic<int> a_seq{0}, a_bits{0}, b_bits{0}, d_bits{0}, chain_kind{0}, doomed{0}, ending{0}, chain_live{0};
    std::atomic<long long> iters{0};
};
PlDiag g_pl_diag;
void pl_diag_print(std::FILE* f) {
    PlDiag& d = g_pl_diag;
    auto bits = [](int b, char* o) {
        std::snprintf(o, 16, "%c%c%c%c%c%c", b & 1 ? 'R' : '-', b & 2 ? 'L' : '-', b & 4 ? 'F' : '-', b & 8 ? 'C' : '-',
                      b & 16 ? 'S' : '-', b & 32 ? 'V' : '-');
        return (const char*) o;
    };
    char ba[16], bb[16], bd[16];
    std::fprintf(f, "  pipelined loop: %lld iterations; A seq %d [%s] B [%s] D [%s] (Ready Launched Finished Committed "
                    "S1-launched S1-done); chain kind %d live %d; doomed %d ending %d\n", d.iters.load(), d.a_seq.load(),
                 bits(d.a_bits.load(), ba), bits(d.b_bits.load(), bb), bits(d.d_bits.load(), bd), d.chain_kind.load(),
                 d.chain_live.load(), d.doomed.load(), d.ending.load());
    const char* names[2][2] = {{"stage 0 even", "stage 0 odd"}, {"stage 1 even", "stage 1 odd"}};
    for (int st = 0; st < 2; ++st)
        for (int par = 0; par < 2; ++par)
            if (d.v[st][par] != nullptr) d.v[st][par]->diag_pipelined(f, names[st][par]);
}

bool launch_blocking() {
#if defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("CUDA_LAUNCH_BLOCKING");
    return v != nullptr && std::atoi(v) != 0;
#endif
}

std::atomic<int64_t> g_req_vram_free_mib{-1};
constexpr int64_t kVramSafeMib =
#ifdef _WIN32
    1024;
#else
    512;
#endif

void stall_report(std::FILE* f, uint64_t layers_during) {
    hero::core::Progress& p = hero::core::progress();
    std::fprintf(f, "hero serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", HERO_VERSION, stage_text().c_str(),
                 (long long) ((hero::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    if (const int64_t vf = g_req_vram_free_mib.load(); vf >= 0) {
        std::fprintf(f, "  VRAM free when this request began: %lld MiB%s\n", (long long) vf,
                     vf >= kVramSafeMib ? "" : " - LOW: a card this full can page GPU memory to system RAM (decode "
                     "falls to a few tok/s, then a window never finishes, #2065); a larger --vram-reserve-mib, a "
                     "smaller --max-context, or 'Prefer No Sysmem Fallback' for the engine in the NVIDIA control panel "
                     "(docs/DETAILS.md) leaves room");
    }
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = hero::core::diag_pool_fn().load()) fn(f);
        if (auto fn = hero::core::diag_verify_fn().load()) fn(f);
        if (auto fn = hero::core::diag_pipeline_fn().load()) fn(f);
#if !defined(_WIN32)
        disk_wait_threads(f);
#endif
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
#if defined(_WIN32)
                     "committed", m.avail_mib, m.faults, "page faults so far"
#else
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
#endif
        );
        std::fflush(f);
    }
#if defined(_WIN32)

    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        using Fn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, int, void*, void*, void*);
        if (auto write = (Fn) GetProcAddress(dbg, "MiniDumpWriteDump")) {
            char path[64];
            std::snprintf(path, sizeof path, "hero-stall-%lu.dmp", (unsigned long) GetCurrentProcessId());
            HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                const int kThreadInfo = 0x1000;
                const BOOL ok = write(GetCurrentProcess(), GetCurrentProcessId(), h, kThreadInfo, nullptr, nullptr, nullptr);
                CloseHandle(h);
                char full[MAX_PATH];
                if (!GetFullPathNameA(path, MAX_PATH, full, nullptr)) std::snprintf(full, sizeof full, "%s", path);
                std::fprintf(f, "  %s the thread stacks to %s (attach it to the issue)\n", ok ? "wrote" : "could not write",
                             full);
            }
        }
    }
#endif
}

void mem_mark(const char* where) {
    static const char* const env = std::getenv("HERO_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "hero trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);

    if (env[0] == '2') {
        const cudaError_t sync_e = cudaDeviceSynchronize();
        const cudaError_t last_e = cudaGetLastError();
        std::fprintf(stderr, "hero trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == cudaSuccess && last_e == cudaSuccess ? "ok" : "ERROR", where, cudaGetErrorString(sync_e),
                     cudaGetErrorString(last_e));
    }
}

bool adapt_nowait() {
    static const bool v = [] { const char* e = std::getenv("HERO_ADAPT_NOWAIT"); return e && e[0] == '1'; }();
    return v;
}

int adapt_lag() {
    static const int v = [] { const char* e = std::getenv("HERO_ADAPT_LAG"); return e ? std::max(1, std::atoi(e)) : 1; }();
    return v;
}

bool adapt_overlap() {
    static const bool v = [] {
        const char* e = std::getenv("HERO_ADAPT_OVERLAP");

        return e && e[0] == '1';
    }();
    return v;
}

bool adapt_evict_sync() {
    static const bool v = [] { const char* e = std::getenv("HERO_ADAPT_EVICT_SYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window) {
    if (cudaMemcpy(back.data(), d_res, host_res.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "hero: res check: the read-back failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    static int printed = 0;
    int64_t bad = 0;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (back[i] != host_res[i]) {
            ++bad;
            if (printed < 20) {
                ++printed;
                std::fprintf(stderr, "hero: res check: window %lld layer %lld expert %lld: host %d, device %d\n",
                             (long long) window, (long long) (i / (size_t) n_expert), (long long) (i % (size_t) n_expert),
                             (int) host_res[i], (int) back[i]);
            }
        }
    return bad;
}

static void print_startup_gpu_report(const std::vector<int>& devices) {
    namespace gr = hero::program::gpu_report;
    std::vector<gr::Card> cards;
    int count = 0, prev = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
    std::vector<int> seen;
    for (const int d : devices) {
        if (d < 0 || d >= count || std::find(seen.begin(), seen.end(), d) != seen.end()) continue;
        seen.push_back(d);
        if (cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        gr::Card c;
        c.index = d;
        c.free_mib = (uint64_t) (free_b >> 20);
        c.total_mib = (uint64_t) (total_b >> 20);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) c.name = prop.name;
        else (void) cudaGetLastError();
#if !defined(HERO_USE_HIP) && !defined(HERO_HIP_GFX906) && !defined(HERO_GPU_METAL)
        char bus[64] = {};
        if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) == cudaSuccess) c.processes_known = gr::query_other_processes(bus, c.processes);
        else (void) cudaGetLastError();
#endif
        cards.push_back(std::move(c));
    }
    if (prev >= 0 && prev < count) (void) cudaSetDevice(prev);
    (void) cudaGetLastError();
    if (cards.empty()) return;
#if defined(_WIN32)
    const uint32_t self = (uint32_t) GetCurrentProcessId();
#else
    const uint32_t self = (uint32_t) getpid();
#endif
    std::fprintf(stderr, "hero generate: GPU memory right now (best effort):\n%s\n",
                 gr::format_gpu_memory_report(cards, self).c_str());
}

int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    for (size_t k = 0; k < idx.size(); ++k) {
        pairs[2 * k] = idx[k];
        pairs[2 * k + 1] = host_res[(size_t) idx[k]];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (int64_t) idx.size();
}

int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, cap * 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    for (int dev : devs) {
        const hero::core::OnDevice on(dev);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d != p) {
            (void) cudaGetLastError();
            cudaFreeHost(p);
            return nullptr;
        }
    }
    return (int32_t*) p;
}

class JobThread {
public:
    JobThread() : th_([this] { loop(); }) {}
    ~JobThread() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        th_.join();
    }
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;
    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(f);
            has_ = true;
            done_.store(false, std::memory_order_release);
        }
        cv_.notify_one();
    }
    bool idle() const { return done_.load(std::memory_order_acquire); }
    void wait() const { while (!idle()) std::this_thread::yield(); }
private:

    static int smt_spare_cpu() {
#if defined(_WIN32)
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len == 0) return -1;
        std::vector<char> buf(len);
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(),
                                              &len))
            return -1;
        int best = -1, core = 0;
        for (const char* p = buf.data(); p < buf.data() + len;
             p += ((const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p)->Size, ++core) {
            const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
            const GROUP_AFFINITY& ga = e->Processor.GroupMask[0];
            int seen = 0;
            for (int bit = 0; bit < 64; ++bit)
                if ((ga.Mask & (1ull << bit)) && ++seen == 2 && core > 0) best = ga.Group * 64 + bit;
        }
        return best;
#else
        return -1;
#endif
    }
    void loop() {

        hero::platform::name_this_thread("hero-adapt-job");
        const char* c = std::getenv("HERO_ADAPT_JOB_CPU");
        const int cpu = c != nullptr ? std::atoi(c) : smt_spare_cpu();
        if (cpu >= 0) (void) hero::kernels::cpu::pin_current_thread(cpu);
        if (c != nullptr) hero::aux_cpus::note_owned_thread();
        else if (cpu < 0) hero::aux_cpus::pin_current_thread();
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return has_ || quit_; });
                if (!has_) return;
                f = std::move(job_);
                has_ = false;
            }
            f();
            done_.store(true, std::memory_order_release);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool has_ = false, quit_ = false;
    std::atomic<bool> done_{true};
    std::thread th_;
};

using ImgKey = hero::core::ConversationImageKey;
using ConvCheckpoint = hero::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

using ConvStateSizes = hero::core::ConversationStateSizes;

ConvStateSizes conv_state_sizes(const hero::core::ModelGeometry& g, const hero::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;

    hero::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

bool checkpoint_save(ConvCheckpoint& c, const hero::core::SessionState& ss, const hero::core::ModelGeometry& g) {
    std::string error;
    if (hero::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    std::fprintf(stderr, "hero serve: checkpoint save: %s\n", error.c_str());
    return false;
}

bool checkpoint_failure_is_survivable() {
    (void) cudaGetLastError();
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool checkpoint_restore(const ConvCheckpoint& c, hero::core::SessionState& ss, const hero::core::ModelGeometry& g) {
    std::string error;
    if (hero::core::conversation_checkpoint_restore(c, ss, g, error)) return true;
    std::fprintf(stderr, "hero serve: checkpoint restore: %s\n", error.c_str());
    return false;
}

class CheckpointPool {
public:
    explicit CheckpointPool(bool on, size_t cap = 2) : on_(on), cap_(cap) {}
    bool on() const { return on_; }
    size_t cap() const { return cap_; }
    size_t held() { std::lock_guard<std::mutex> lk(mu_); return free_.size(); }
    void give(ConvCheckpoint&& c) {
        if (!on_ || c.gdn.empty()) return;
        hero::core::conversation_checkpoint_join(c.gdn.data());
        clear_marks(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.size() < cap_) free_.push_back(std::move(c));
    }
    ConvCheckpoint take() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on_ || free_.empty()) return ConvCheckpoint{};
        ConvCheckpoint c = std::move(free_.back());
        free_.pop_back();
        return c;
    }

    template <class Drop> void erase_if(std::vector<ConvCheckpoint>& v, Drop drop) {
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (drop(static_cast<const ConvCheckpoint&>(v[i]))) { give(std::move(v[i])); continue; }
            if (w != i) v[w] = std::move(v[i]);
            ++w;
        }
        v.erase(v.begin() + (std::ptrdiff_t) w, v.end());
    }
private:
    static void clear_marks(ConvCheckpoint& c) {
        c.ids.clear(); c.imgs.clear(); c.used = 0; c.pinned = false; c.dev_tag = 0;
        for (ConvCheckpoint& part : c.stage_parts) clear_marks(part);
    }
    bool on_;
    size_t cap_;
    std::mutex mu_;
    std::vector<ConvCheckpoint> free_;
};

class StageThreads {
public:
    StageThreads() = default;
    StageThreads(const StageThreads&) = delete;
    StageThreads& operator=(const StageThreads&) = delete;
    ~StageThreads() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        go_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    void run(size_t n, const std::function<void(size_t)>& job) {
        if (n == 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (threads_.size() + 1 < n) {
                const size_t k = threads_.size() + 1;
                threads_.emplace_back([this, k] { loop(k); });
            }
            job_ = &job;
            n_ = n;
            pending_ = n - 1;
            ++round_;
        }
        go_.notify_all();
        job(0);
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [&] { return pending_ == 0; });
        job_ = nullptr;
    }
    static void spread_current_thread() {
#if defined(__linux__)

        cpu_set_t all;
        CPU_ZERO(&all);
        for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &all);
        (void) sched_setaffinity(0, sizeof all, &all);
        hero::aux_cpus::pin_current_thread();
#endif
    }
private:
    void loop(size_t k) {
        hero::platform::name_this_thread("hero-ckpt", (int) k);
        spread_current_thread();
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            go_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            if (k >= n_) continue;
            const std::function<void(size_t)>* job = job_;
            lk.unlock();
            (*job)(k);
            lk.lock();
            if (--pending_ == 0) done_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable go_, done_;
    std::vector<std::thread> threads_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t n_ = 0, pending_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};

bool load_control_vectors(const Options& o, const hero::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            hero::GgufFile f(path);
            const hero::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const hero::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                std::fprintf(stderr, "hero generate: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const hero::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!hero::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err)) return false;
    {
        hero::core::SessionIdentityBuilder b(0x43564543ull);
        b.i64("mode", o.cvec_mode);
        b.i64("first", first);
        b.i64("last", last);
        b.i64("single", single);
        b.bytes("dir", dir.data(), dir.size() * sizeof(float));
        b.bytes("scale", s.data(), s.size() * sizeof(float));
        digest = b.digest();
        if (digest == 0) digest = 1;
    }
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");

    std::fprintf(stderr, "hero generate: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

static bool pcie_auto_split_ok() {
    static const bool on = [] { const char* v = std::getenv("HERO_PCIE_AUTO_SPLIT"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

[[maybe_unused]] static bool decode_defaults_arch_ok() {
#if defined(HERO_USE_HIP)
    int dev = 0;
    cudaDeviceProp p{};
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           hero::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
#else
    return true;
#endif
}

[[maybe_unused]] static bool mtp_first_default_on() {
#if defined(HERO_USE_HIP)
    return decode_defaults_arch_ok();
#else
    return false;
#endif
}

[[maybe_unused]] static bool pcie_share_gfx12_default() {
#if defined(HERO_USE_HIP)
    return decode_defaults_arch_ok();
#else
    return false;
#endif
}

[[maybe_unused]] static bool pcie_auto_fork_arch_ok() {
#if defined(HERO_USE_HIP)
    const char* pfd = std::getenv("HERO_PCIE_FRAC_DEFAULT");
    return pfd != nullptr && std::strcmp(pfd, "auto") == 0;
#else
    return false;
#endif
}

double g_last_h2d_gbps = -1.0;
double probe_pcie_h2d_gbps(std::string* samples = nullptr) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);
    cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
    float ms[kBursts] = {};
#if defined(HERO_USE_HIP) && defined(_WIN32)

    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    for (int b = 0; b < kBursts && ok; ++b) {
        const Clock::time_point t0 = Clock::now();
        cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        ms[b] = (float) std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
#else

    cudaEvent_t ev[kBursts + 1];
    int n_ev = 0;
    while (n_ev <= kBursts && cudaEventCreate(&ev[n_ev]) == cudaSuccess) ++n_ev;
    bool ok = n_ev == kBursts + 1;
    if (ok) {
        cudaEventRecord(ev[0]);
        for (int b = 0; b < kBursts; ++b) {
            cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
            cudaEventRecord(ev[b + 1]);
        }
        ok = cudaEventSynchronize(ev[kBursts]) == cudaSuccess;
        for (int b = 0; b < kBursts && ok; ++b) ok = cudaEventElapsedTime(&ms[b], ev[b], ev[b + 1]) == cudaSuccess;
    }
    for (int i = 0; i < n_ev; ++i) cudaEventDestroy(ev[i]);
#endif
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    for (int b = 0; b < kBursts && ok; ++b) {
        const double s = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
        bw = std::max(bw, s);
        if (samples != nullptr) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s%.1f", b == 0 ? "" : " ", s);
            *samples += buf;
        }
    }
    if (!ok) (void) cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    if (bw > 0.0) g_last_h2d_gbps = bw;
    return bw;
}

hero::kernels::cpu::PoolAffinity measure_pool_affinity(hero::core::ExpertSource* src, int workers, bool host_works,
                                                         int tasks) {
    namespace cpu = hero::kernels::cpu;
    using Clock = std::chrono::steady_clock;
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    const cpu::CpuTopology topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::PCores);
    if (!topo.is_hybrid) {
        std::fprintf(stderr, "hero generate: --pool-affinity measure: this CPU is not a hybrid one; the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    constexpr int kExperts = 2, kTok = 4, kRounds = 10, kBlocks = 3;
    const int64_t nl = lay.n_layers;
    std::vector<const uint8_t*> blobs((size_t) nl * kExperts, nullptr);
    bool have = src != nullptr && lay.native && (int64_t) lay.fmt.size() >= nl && nl > 0;
    uint32_t seed = 12345u;
    for (int64_t l = 0; have && l < nl; ++l)
        for (int j = 0; j < kExperts; ++j) {
            seed = seed * 1664525u + 1013904223u;
            const uint8_t* b = src->blob(l, (int64_t) ((seed >> 8) % (uint32_t) lay.n_expert));
            if (b == nullptr) { have = false; break; }
            blobs[(size_t) l * kExperts + (size_t) j] = b;
        }
    if (!have) {
        std::fprintf(stderr, "hero generate: --pool-affinity measure needs a native pack with its experts in RAM; "
                             "the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    std::vector<uint8_t> nact((size_t) nl * kTok * cpu::kNativeActBytes);
    std::vector<cpu::ActQ> qact((size_t) nl * kTok);
    std::vector<float> x((size_t) cpu::H), out((size_t) kExperts * kTok * cpu::H);
    for (int64_t l = 0; l < nl; ++l)
        for (int t = 0; t < kTok; ++t) {
            for (int i = 0; i < cpu::H; ++i) x[(size_t) i] = std::sin((float) (i + 13 * t + 7 * (int) l) * 0.031f);
            const size_t at = (size_t) l * kTok + (size_t) t;
            if (cpu::q2_native_kernels(lay.fmt[(size_t) l].gu_type)) cpu::act_quant_any(x.data(), cpu::H, qact[at]);
            else cpu::native_quant_act(lay.fmt[(size_t) l], x.data(), nact.data() + at * cpu::kNativeActBytes);
        }
    int n_workers[2] = {0, 0};
    auto block = [&](cpu::PoolAffinity aff, int which) -> double {
        cpu::ExpertPool pool(workers, true, host_works, aff, tasks);
        n_workers[which] = pool.workers();
        const int host = cpu::planned_host_core(aff);
        cpu::ThreadAffinity prev;
        if (host >= 0) prev = cpu::pin_current_thread(host);
        cpu::ExpertJobMulti jobs[kExperts];
        double ms = 0.0;
        for (int r = -1; r < kRounds; ++r)
            for (int64_t l = 0; l < nl; ++l) {
                for (int j = 0; j < kExperts; ++j) {
                    jobs[j].blob = blobs[(size_t) l * kExperts + (size_t) j];
                    jobs[j].nt = kTok;
                    for (int t = 0; t < kTok; ++t) {
                        const size_t at = (size_t) l * kTok + (size_t) t;
                        jobs[j].act[t] = &qact[at];
                        jobs[j].nact[t] = nact.data() + at * cpu::kNativeActBytes;
                        jobs[j].out[t] = out.data() + ((size_t) j * kTok + (size_t) t) * cpu::H;
                    }
                }
                const Clock::time_point t0 = Clock::now();
                pool.run_split_multi_native(lay.fmt[(size_t) l], jobs, kExperts);
                const Clock::time_point t1 = Clock::now();
                if (r >= 0) ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                while (std::chrono::duration<double, std::micro>(Clock::now() - t1).count() < 150.0) {}
            }
        if (host >= 0) cpu::restore_thread_affinity(prev);
        return ms / kRounds;
    };
    double all_ms[kBlocks], p_ms[kBlocks];
    for (int b = 0; b < kBlocks; ++b) {
        all_ms[b] = block(cpu::PoolAffinity::All, 0);
        p_ms[b] = block(cpu::PoolAffinity::PCores, 1);
    }
    std::sort(all_ms, all_ms + kBlocks);
    std::sort(p_ms, p_ms + kBlocks);
    const double a = all_ms[kBlocks / 2], p = p_ms[kBlocks / 2];
    const bool take_p = p <= a * 1.10;
    std::fprintf(stderr, "hero generate: --pool-affinity measure: %d experts x %d tokens per layer over %lld layers: "
                         "all (%d workers) %.2f ms, p-cores (%d workers) %.2f ms (medians of %d) -> %s\n",
                 kExperts, kTok, (long long) nl, n_workers[0], a, n_workers[1], p, kBlocks, take_p ? "p-cores" : "all");
    return take_p ? cpu::PoolAffinity::PCores : cpu::PoolAffinity::All;
}

std::thread g_warm_thr;
struct WarmJoin { ~WarmJoin() { if (g_warm_thr.joinable()) g_warm_thr.join(); } } g_warm_join;

uint64_t nibble_max_slot_bytes() {
    const auto& lay = hero::kernels::cpu::expert_layout();
    uint64_t m = lay.max_blob;
    if (nib::any_on())
        for (int64_t l = 0; l < lay.n_layers; ++l) m = std::max<uint64_t>(m, nib::slot_bytes(l));
    return m;
}

#if HERO_EXPERT_NIBBLE_BUILT

struct NibbleCache {
    static constexpr int64_t kBatch = 64;
    struct Pending { int32_t expert, slot; const uint8_t* blob; };
    struct Batch { int32_t layer; int64_t at, n; };
    hero::core::ExpertCache* cache = nullptr;
    int dev = 0;
    std::vector<std::vector<Pending>> pending;
    std::vector<Batch> batches;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<int32_t> slots;
    unsigned long long* h_ptrs = nullptr;
    unsigned long long* d_ptrs = nullptr;
    unsigned long long* d_ref = nullptr;
    unsigned long long* d_now = nullptr;
    unsigned long long* d_bad = nullptr;
    uint8_t* staging = nullptr;
    uint64_t raw_max = 0;
    cudaStream_t stream = nullptr;
    int64_t cap = 0, n = 0;
    double seconds = 0;

    bool active() const { return cache != nullptr; }

    static std::string cuda_fail(const char* what, cudaError_t e) { return std::string(what) + ": " + cudaGetErrorString(e); }

    bool begin(hero::core::ExpertCache& c, int64_t want, std::string& err) {
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        cache = &c;
        cap = want > 0 ? want : 1;
        const auto& lay = hero::kernels::cpu::expert_layout();
        pending.assign((size_t) lay.n_layers, {});
        for (int64_t l = 0; l < lay.n_layers; ++l)
            if (nib::layer(l).on) raw_max = std::max<uint64_t>(raw_max, nib::layer(l).raw_bytes);
        cudaError_t e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaMallocHost((void**) &h_ptrs, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_ptrs, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_ref, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_now, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_bad, (size_t) lay.n_layers * 8);
        if (e == cudaSuccess) e = cudaMemsetAsync(d_bad, 0, (size_t) lay.n_layers * 8, stream);
        if (e == cudaSuccess) e = cudaMalloc((void**) &staging, (size_t) ((uint64_t) kBatch * raw_max));
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill's buffers", e);
            return false;
        }
        if (const int rc = nib::prepare((void*) stream); rc != 0) {
            err = std::string("the 4-bit fill's GGUF codebooks: ") +
                  (rc == (int) cudaErrorInvalidValue ? "a grid entry is not unique" : cudaGetErrorString((cudaError_t) rc));
            return false;
        }
        return true;
    }

    bool add(int32_t layer, int32_t expert, int32_t slot, const uint8_t* blob, std::string& err) {
        auto& q = pending[(size_t) layer];
        q.push_back({expert, slot, blob});
        return (int64_t) q.size() < kBatch || flush(layer, err);
    }

    bool flush(int32_t layer, std::string& err) {
        auto& q = pending[(size_t) layer];
        if (q.empty()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const nib::LayerVram& L = nib::layer(layer);
        const int64_t k = (int64_t) q.size();
        if (n + k > cap) {
            err = "the 4-bit fill was given more converted pairs than it counted";
            return false;
        }
        cudaError_t e = cudaSuccess;
        for (int64_t i = 0; i < k && e == cudaSuccess; ++i) {
            uint8_t* dst = cache->device_slot(q[(size_t) i].slot);
            if (dst == nullptr || cache->slot_room(q[(size_t) i].slot) < L.hashed) {
                err = "the 4-bit fill: slot " + std::to_string(q[(size_t) i].slot) +
                      (dst == nullptr ? " is outside the cache" : " is smaller than a 4-bit slot");
                return false;
            }
            h_ptrs[n + i] = (unsigned long long) (uintptr_t) dst;
            e = cudaMemcpyAsync(staging + (uint64_t) i * L.raw_bytes, q[(size_t) i].blob, (size_t) L.raw_bytes,
                                cudaMemcpyHostToDevice, stream);
        }
        if (e == cudaSuccess) e = cudaMemcpyAsync(d_ptrs + n, h_ptrs + n, (size_t) k * 8, cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill's copies in", e);
            return false;
        }
        auto m2 = [&](const char* what, int rc) -> bool {
            if (rc == 0) return true;
            err = std::string("the 4-bit ") + what + ": " + cudaGetErrorString((cudaError_t) rc);
            return false;
        };
        if (!m2("transcoder", nib::transcode(L, staging, k, d_ptrs + n, d_bad + layer, (void*) stream))) return false;
        for (int64_t i = 0; i < k && e == cudaSuccess; ++i)
            e = cudaMemcpyAsync((uint8_t*) (uintptr_t) h_ptrs[n + i] + nib::kDownOff,
                                staging + (uint64_t) i * L.raw_bytes + L.raw_down_off, (size_t) L.down_bytes,
                                cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill's down rows", e);
            return false;
        }
        if (!m2("GGUF check", nib::check_gguf(L, staging, k, d_ptrs + n, d_bad + layer, (void*) stream))) return false;
        if (!m2("slot hash", nib::hash_slots(L, d_ptrs + n, k, d_ref + n, (void*) stream))) return false;

        for (const Pending& p : q) {
            pairs.emplace_back(layer, p.expert);
            slots.push_back(p.slot);
        }
        batches.push_back({layer, n, k});
        n += k;
        q.clear();
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool finish(std::string& err) {
        for (int32_t l = 0; l < (int32_t) pending.size(); ++l)
            if (!flush(l, err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaStreamSynchronize(stream);
        std::vector<unsigned long long> bad(pending.size(), 0);
        if (e == cudaSuccess) e = cudaMemcpy(bad.data(), d_bad, bad.size() * 8, cudaMemcpyDeviceToHost);
        if (staging != nullptr) (void) cudaFree(staging);
        staging = nullptr;
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill", e);
            return false;
        }
        for (size_t l = 0; l < bad.size(); ++l)
            if (bad[l] != 0) {
                char b[192];
                std::snprintf(b, sizeof b, "%slayer %zu (%s): %llu items or words do not round-trip", err.empty() ? "" : "; ",
                              l, nib::fmt_name(nib::layer((int64_t) l).gu_type), bad[l]);
                err += b;
            }
        if (!err.empty()) {
            err += " - the 4-bit code does not hold these weights (HERO_EXPERT_NIBBLE_SKIP=<layers> keeps a layer's "
                   "GGUF blocks)";
            return false;
        }
        return true;
    }

    bool check(int32_t layer, int32_t expert, const uint8_t* raw, std::string& err) const {
        int64_t at = -1;
        for (size_t i = 0; i < pairs.size() && at < 0; ++i)
            if (pairs[i].first == layer && pairs[i].second == expert) at = (int64_t) i;
        if (at < 0 || raw == nullptr) {
            err = "the 4-bit check: no converted slot or no GGUF blob for layer " + std::to_string(layer) + " expert " +
                  std::to_string(expert);
            return false;
        }
        const nib::LayerVram& L = nib::layer(layer);
        std::vector<uint8_t> got((size_t) L.hashed);
        unsigned long long h = 0;
        cudaError_t e = cudaMemcpy(got.data(), cache->device_slot(slots[(size_t) at]), got.size(), cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) e = cudaMemcpy(&h, d_ref + at, 8, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit check's read back", e);
            return false;
        }
        const char* why = nib::hash_host(got.data(), L.hashed) != h ? "the device slot hash differs from the host reference"
                        : std::memcmp(got.data() + nib::kDownOff, raw + L.raw_down_off, (size_t) L.down_bytes) != 0
                            ? "the down rows differ from the GGUF blob's"
                            : nullptr;
        if (why != nullptr) {
            err = "layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " (" + nib::fmt_name(L.gu_type) +
                  "): " + why;
            return false;
        }
        return true;
    }

    bool recheck(std::string& err, int64_t& bad_layer) {
        bad_layer = -1;
        if (n == 0) return true;
        const hero::core::OnDevice on(dev);
        for (const Batch& b : batches) {
            const int rc = nib::hash_slots(nib::layer(b.layer), d_ptrs + b.at, b.n, d_now + b.at, (void*) stream);
            if (rc != 0) {
                err = cuda_fail("the slot hash", (cudaError_t) rc);
                return false;
            }
        }
        std::vector<unsigned long long> ref((size_t) n), now((size_t) n);
        cudaError_t e = cudaStreamSynchronize(stream);
        if (e == cudaSuccess) e = cudaMemcpy(ref.data(), d_ref, (size_t) n * 8, cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) e = cudaMemcpy(now.data(), d_now, (size_t) n * 8, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            err = cuda_fail("the slot hash read back", e);
            return false;
        }
        for (int64_t i = 0; i < n; ++i)
            if (ref[(size_t) i] != now[(size_t) i]) {
                char b[224];
                std::snprintf(b, sizeof b, "CUDA%d: layer %d expert %d (slot %d) hashes %016llx, %016llx at load", dev,
                              (int) pairs[(size_t) i].first, (int) pairs[(size_t) i].second, (int) slots[(size_t) i],
                              now[(size_t) i], ref[(size_t) i]);
                err = b;
                bad_layer = pairs[(size_t) i].first;
                return false;
            }
        return true;
    }
};
#else

struct NibbleCache {
    int64_t n = 0;
    double seconds = 0;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    bool active() const { return false; }
    bool begin(hero::core::ExpertCache&, int64_t, std::string& err) { err = "the 4-bit slots are not in this build"; return false; }
    bool add(int32_t, int32_t, int32_t, const uint8_t*, std::string& err) { err = "the 4-bit slots are not in this build"; return false; }
    bool finish(std::string&) { return true; }
    bool check(int32_t, int32_t, const uint8_t*, std::string& err) const { err = "the 4-bit slots are not in this build"; return false; }
    bool recheck(std::string&, int64_t& bad_layer) { bad_layer = -1; return true; }
};
#endif

std::string nibble_refusal(const Options& o) {
    const nib::Config& c = nib::config();
    if (!c.error.empty()) return c.error;
#if !HERO_EXPERT_NIBBLE_BUILT || !defined(HERO_NATIVE_EXPERTS)
    (void) o;
    return "the 4-bit slots and their kernels are in the CUDA build with HERO_EXPERIMENTAL_SM60 and native experts only";
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return "no CUDA device";
    }
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return "cannot read CUDA" + std::to_string(d) + "'s properties";
        }
        if (p.major != 6 || p.minor != 0)
            return "CUDA" + std::to_string(d) + " (" + p.name + ") is compute capability " + std::to_string(p.major) + "." +
                   std::to_string(p.minor) + ": the 4-bit slots are for compute capability 6.0 (GP100) only";
    }
    if (std::string e = nib::env_conflicts(); !e.empty()) return e;
    if (o.peer_device >= 1) return "--peer-device (its cache holds GGUF blobs)";
    for (size_t r = 0; r < o.expert_cache_remote.size(); ++r)
        if (o.expert_cache_remote[r] > 0 || o.expert_cache_remote_auto[r])
            return "remote expert caches (--expert-cache-device1..3 hold GGUF blobs)";
    if (o.kv_grow) return "--kv-grow (the elastic K/V moves slots at their GGUF size)";
    if (o.vram_elastic) return "--vram-elastic (it refills slots with GGUF blobs)";
    if (o.expert_profile.empty())
        return "no --expert-profile (every expert must be VRAM-resident from the profile fill)";
    if (o.expert_cache == 0) return "--expert-cache 0 (no VRAM slots to convert)";
    return {};
#endif
}

}

static double ple_direct_rows_per_s(hero::kernels::PleTable& t) {
    const uint64_t n = t.rows();
    if (n < 4096) return -1.0;
    constexpr size_t kTok = 4;
    std::vector<uint32_t> rows(kTok * 16);
    std::vector<float> out(kTok * 2560);
    uint64_t x = 0x9E3779B97F4A7C15ull ^ n;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done = 0;
    double el = 0;
    for (int b = 0; b < 64; ++b) {
        for (auto& r : rows) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; r = (uint32_t) (x % n); }
        std::string e;
        if (!t.gather_batch(rows.data(), kTok, out.data(), e)) return -1.0;
        done += rows.size();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.6) break;
    }
    return el > 0 ? (double) done / el : -1.0;
}

#if defined(HERO_USE_HIP) && !defined(HERO_HIP_GFX906)

static void prime_hw_queues() {
    const char* env = std::getenv("HERO_HIP_QUEUE_PRIME");
    if (env != nullptr && std::strcmp(env, "0") == 0) return;
    const char* pv = std::getenv("HERO_PRIMARY_DEVICE");
    const int dev = pv != nullptr && std::atoi(pv) > 0 ? std::atoi(pv) : 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || dev >= n_dev) { (void) cudaGetLastError(); return; }
    const char* spec = env != nullptr && env[0] != 0 ? env : nullptr;
    if (spec == nullptr) {
#if defined(_WIN32)
        return;
#else
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !hero::kernels::gfx_arch_is_gfx12(prop.gcnArchName)) {
            (void) cudaGetLastError();
            return;
        }

        const char* cap = std::getenv("GPU_MAX_HW_QUEUES");
        if (cap != nullptr && std::atoi(cap) >= 1 && std::atoi(cap) <= 2) {
            std::fprintf(stderr, "hero generate: GPU queues not primed: GPU_MAX_HW_QUEUES=%s leaves none for the draft stream "
                                 "(HERO_HIP_QUEUE_PRIME=nn primes them anyway)\n", cap);
            return;
        }
        spec = "nn";
#endif
    }
    if (dev != 0 && cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    void* buf = nullptr;
    if (cudaMalloc(&buf, 256) != cudaSuccess) { (void) cudaGetLastError(); return; }
    int lo = 0, hi = 0;
    const bool have_prio = hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess;
    std::vector<cudaStream_t> ss;
    for (const char* c = spec; *c != 0; ++c) {
        cudaStream_t s = nullptr;
        const bool ok = (*c == 'h' && have_prio) ? hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi) == hipSuccess
                                                 : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) continue;
        cudaMemsetAsync(buf, 0, 256, s);
        cudaStreamSynchronize(s);
        ss.push_back(s);
    }
    for (cudaStream_t s : ss) cudaStreamDestroy(s);
    cudaFree(buf);
    (void) cudaGetLastError();
    std::fprintf(stderr, "hero generate: opened %zu GPU queues in a fixed order (HERO_HIP_QUEUE_PRIME=0 turns it off)\n", ss.size());
}
#endif

static bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                                  int window, double min_p) {
    const char* why = nullptr;
#if defined(HERO_GPU_METAL)
    why = "the Metal engine has no gated verifier";
#endif
    if (why == nullptr && !serial_single_device) why = "it needs serial decode on one device";
    if (why == nullptr && (lookup_chain != 0 || adapt_swaps != 0 || pcie_share))
        why = "it needs --lookup-chain 0, --adapt-swaps 0 and --pcie-frac 0";
    if (why == nullptr && own_window_rule) why = "HERO_SPEC_COST, HERO_SPEC_T_CYCLE, DFlash2 and --spec-corrupt change the window by their own rule";
    if (why == nullptr && window > hero::core::gated::kRows) why = "the window is wider than 8 rows";
    if (why == nullptr && (!std::isfinite(min_p) || min_p < 0.0)) why = "--spec-min-p must be a finite number >= 0";
    if (why == nullptr) return true;
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "hero: HERO_SPEC_PROB=1 keeps the older acceptance rule in this run (%s). That rule's output "
                             "distribution is off when the confidence gate fails; HERO_SPEC_PROB_GATE=top is exact here.\n", why);
    }
    return false;
}

class GatedDraftLimit {
public:
    GatedDraftLimit(hero::core::MtpDrafter& mtp, bool active, int configured_mtp,
                    int64_t next_target_pos, int64_t context_end)
        : mtp_(mtp), active_(active), configured_(configured_mtp - 1) {
        if (active_) {
            const int64_t room = std::max<int64_t>(0, context_end - next_target_pos);
            mtp_.set_max_drafts((int) std::min<int64_t>(configured_, std::max<int64_t>(0, room - 1)));
        }
    }
    ~GatedDraftLimit() { if (active_) mtp_.set_max_drafts(configured_); }
    GatedDraftLimit(const GatedDraftLimit&) = delete;
    GatedDraftLimit& operator=(const GatedDraftLimit&) = delete;
private:
    hero::core::MtpDrafter& mtp_;
    bool active_;
    int configured_;
};

static bool prepare_gated_window(hero::core::gated::Packet& packet,
                                 const hero::core::MtpDrafter::DraftResult& generation,
                                 hero::spec::SuffixDrafter& suffix, const hero::spec::DraftPolicy& policy,
                                 bool suffix_enabled, bool initial, int room, int configured_mtp,
                                 int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                                 const float* scores, int32_t* suffix_tokens, int& match, std::string& err) {
    if (room < 1 || generation.budget < 0 || generation.generated < 0 ||
        generation.generated > generation.budget || generation.budget >= room) {
        err = "gated proposal: invalid context room or producer result";
        return false;
    }
    hero::core::gated::RootChoice root;
    match = 0;
    if (suffix_enabled && !initial && room > 1) {
        const int k = suffix.propose(room - 1, suffix_tokens);
        match = suffix.last_match();
        if (k > 0) {

            const auto pick = policy.choose(std::min(configured_mtp, room), k, match);
            root.eligible = pick.lookup;
            root.rescue_id = suffix_tokens[0];
            root.window = pick.t;
        }
    }
    if (!hero::core::gated::make_packet(packet, q, drafts, scores, generation.generated, generation.budget,
                                         room, vocab, threshold, initial, root)) {
        err = std::string("gated proposal: ") + packet.error;
        return false;
    }
    return true;
}

int main(int argc, char** argv) {

    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(HERO_USE_HIP) && defined(_WIN32)
    {

        wchar_t exe[MAX_PATH * 2] = {};
        const DWORD n = GetModuleFileNameW(nullptr, exe, (DWORD) (sizeof(exe) / sizeof(exe[0])));
        if (n > 0 && n < sizeof(exe) / sizeof(exe[0])) {
            std::wstring dir(exe, n);
            const size_t cut = dir.find_last_of(L"\\/");
            if (cut != std::wstring::npos) {
                dir.resize(cut);
                dir += L"\\rocm\\bin";
                if (GetFileAttributesW(dir.c_str()) != INVALID_FILE_ATTRIBUTES) SetDllDirectoryW(dir.c_str());
            }
        }
    }
#endif

    for (int i = 1; i < argc && i < 3; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("hero %s\n", HERO_VERSION);
            return 0;
        }

        if (std::strcmp(argv[i], "--families") == 0) {
            std::printf("qwen4exp\n");
            return 0;
        }
    }
#if (defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)) && !defined(_WIN32)

    if (std::getenv("HERO_ARENA_MMAP") && std::getenv("HERO_ARENA_MMAP")[0] == '1')
        setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);
#endif

    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
    if (launch_blocking())
        std::fprintf(stderr, "warning: CUDA_LAUNCH_BLOCKING=1: the verify windows cannot run with blocking launches, so "
                             "the first one after a prompt hangs until the watchdog ends the engine (#1341). Unset it; "
                             "HERO_PF_STEP_SYNC=1 narrows down a failing prompt step without it\n");

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--gpu") continue;

        const char* envname = "CUDA_VISIBLE_DEVICES";
#if defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)
        envname = "HIP_VISIBLE_DEVICES";
#endif
        const char* prev = std::getenv(envname);
        if (prev && prev[0] && std::string(prev) != argv[i + 1])
            std::fprintf(stderr, "warning: --gpu %s overrides %s=%s from the environment\n", argv[i + 1], envname, prev);
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        _putenv_s(envname, argv[i + 1]);
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
        setenv(envname, argv[i + 1], 1);
#endif
        break;
    }
#if defined(HERO_USE_HIP) && !defined(HERO_HIP_GFX906)
    prime_hw_queues();
#endif
    Options o;
    const auto parse_status = hero::program::parse_options(argc, argv, o);
    if (parse_status == hero::program::ParseStatus::Help) return 0;
    if (parse_status == hero::program::ParseStatus::Error) return 2;
#if defined(HERO_USE_HIP)
    {

        cudaDeviceProp ad{};
        if (cudaGetDeviceProperties(&ad, 0) == cudaSuccess) {

            bool all_igpu = ad.integrated != 0;
            int ndev = 0;
            if (all_igpu && cudaGetDeviceCount(&ndev) == cudaSuccess) {
                for (int d = 1; d < ndev && d < 64; ++d) {
                    cudaDeviceProp od{};
                    if (cudaGetDeviceProperties(&od, d) != cudaSuccess || od.integrated == 0 ||
                        std::strncmp(od.gcnArchName, ad.gcnArchName, 7) != 0) { all_igpu = false; (void) cudaGetLastError(); break; }
                }
            }
            hero::core::apply_arch_defaults(ad.gcnArchName, all_igpu);
#if defined(_WIN32)
            const bool win_host = true;
#else
            const bool win_host = false;
#endif

            if (hero::core::igpu_uma_arena_default(ad.gcnArchName, all_igpu, win_host))
                hero::core::arena_uma_no_register_flag().store(true);

            if (win_host && all_igpu && o.prefill_auto_bare && o.prefill_auto_cap > 0 && std::strncmp(ad.gcnArchName, "gfx1151", 7) == 0) {
                const char* c1 = std::getenv("HERO_GFX1151_CHUNK");
                const char* d1 = std::getenv("HERO_GFX1151_DEFAULTS");
                if (!(c1 != nullptr && c1[0] == '0') && !(d1 != nullptr && d1[0] == '0')) {
                    o.prefill_auto_cap = 0;
                    o.prefill_chunk = std::max<int64_t>(o.prefill_chunk, 8192);
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
#if !defined(HERO_USE_HIP) && !defined(HERO_GPU_METAL)
    {

        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
            }
            if (same) { hero::core::apply_nv_defaults(m0, n0); hero::core::apply_spec_adapt_default(m0, n0); }
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(HERO_USE_HIP) && !defined(_WIN32)
    if (o.prefill_auto_bare && o.prefill_auto_cap == 0) {

        const char* c0 = std::getenv("HERO_GFX12_CHUNK");
        const char* d0 = std::getenv("HERO_GFX12_DEFAULTS");
        cudaDeviceProp cp{};
        if (!(c0 != nullptr && c0[0] == '0') && !(d0 != nullptr && d0[0] == '0') &&
            cudaGetDeviceProperties(&cp, 0) == cudaSuccess && hero::kernels::gfx_arch_is_gfx12(cp.gcnArchName)) {
            o.prefill_auto_max = 16384;
            o.prefill_chunk = 16384;
            o.prefill_gfx12_16k = true;
            std::fprintf(stderr, "hero generate: gfx12: --prefill auto may take chunks up to 16384 (HERO_GFX12_CHUNK=0 keeps 8192)\n");
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(HERO_HIP_GFX906)
    {

        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess) {
            for (int d = 0; d < n_dev; ++d) {
                cudaDeviceProp wp{};
                if (cudaGetDeviceProperties(&wp, d) == cudaSuccess && wp.warpSize != 64) {
                    std::fprintf(stderr, "hero generate: this engine was built for gfx906 (wave64, HERO_HIP_GFX906), but GPU %d "
                                         "(%s) has %d-lane waves: use the ready-made engine for that card, or hide it "
                                         "(HIP_VISIBLE_DEVICES)\n", d, wp.name, wp.warpSize);
                    return 2;
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
    hero::core::set_coupled_draft(o.coupled_draft);
    {
        std::string hc = o.host_core;
        if (hc.empty())
            if (const char* e = std::getenv("HERO_HOST_CORE")) hc = e;
        if (hc == "last") hero::kernels::cpu::set_host_core(hero::kernels::cpu::HostCore::Last);
        if (hc == "sibling") hero::kernels::cpu::set_host_core(hero::kernels::cpu::HostCore::Sibling);
    }
    {

        std::string pc = o.pool_cores;
        if (pc.empty())
            if (const char* e = std::getenv("HERO_POOL_CORES")) pc = e;
        if (!pc.empty()) {
            std::vector<int> cpus;
            std::string perr;
            if (hero::kernels::cpu::parse_pool_cores(pc, cpus, perr)) hero::kernels::cpu::set_pool_cores(cpus);
            else std::fprintf(stderr, "hero generate: --pool-cores: %s; the pool uses its default placement\n", perr.c_str());
        }
    }
    {

        std::string ac = o.aux_cpus;
        if (ac.empty())
            if (const char* e = std::getenv("HERO_AUX_CPUS")) ac = e;
        std::string aerr;
        if (!hero::aux_cpus::configure(ac, aerr)) {
            std::fprintf(stderr, "hero generate: HERO_AUX_CPUS: %s\n", aerr.c_str());
            return 2;
        }
    }
    hero::core::set_peer_portable(o.peer_device >= 1);
    {
        int64_t mib = o.memory_limit_mib;
        if (mib < 0) {
            const char* env = std::getenv("HERO_MEMORY_LIMIT_MIB");
            if (env != nullptr && env[0] != '\0') {
                const size_t len = std::strlen(env);
                const auto parsed = std::from_chars(env, env + len, mib);
                if (parsed.ec != std::errc{} || parsed.ptr != env + len || mib < 0 || mib > INT64_MAX / (1024 * 1024)) {
                    std::fprintf(stderr, "HERO_MEMORY_LIMIT_MIB needs a nonnegative integer within range (got \"%s\")\n", env);
                    return 2;
                }
            } else mib = 0;
        }
        hero::core::set_memory_limit_bytes((uint64_t) mib << 20);
        if (o.serve || mib > 0) {
            constexpr double GiB = 1073741824.0;
            const auto mem = hero::core::sample_host_memory();
            if (!mem) {
                std::fprintf(stderr, "hero generate: memory guard: the available RAM cannot be read; parking and session "
                                     "save/restore are refused\n");
            } else {
                std::fprintf(stderr, "hero generate: memory guard: limit %.1f GiB (source: %s), current %.1f GiB, "
                                     "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB%s), "
                                     "floor %lld MiB\n",
                             (double) mem->limit / GiB, hero::core::memory_source_name(mem->source),
                             (double) mem->current / GiB, (double) mem->credit / GiB, (double) mem->available / GiB,
                             (double) mem->mem_available / GiB,
                             mib > 0 ? (", --memory-limit-mib " + std::to_string((long long) mib)).c_str() : "",
                             (long long) o.conversation_cache_min_free_mib);
            }
        }
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        std::fprintf(stderr, "hero serve: warning: conversation caching is disabled by %s\n",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");

    const int primary_device = [] {
        const char* v = std::getenv("HERO_PRIMARY_DEVICE");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n > 0 ? n : 0;
    }();
    hero::core::set_primary_device(primary_device);

    const bool pcie_given = o.pcie_frac >= 0.0;
    hero::core::TimelineDispatch timeline;
    const char* profile_text = std::getenv("FULCRUM_PROFILE");
    const char* trace_path = std::getenv("FULCRUM_TRACE");
    if (!profile_text && (trace_path || std::getenv("FULCRUM_SLOTS") || std::getenv("FULCRUM_STAGE") || std::getenv("FULCRUM_CACHE"))) {
        std::fprintf(stderr, "hero: FULCRUM_TRACE, FULCRUM_SLOTS, FULCRUM_CACHE and FULCRUM_STAGE require FULCRUM_PROFILE\n");
        return 2;
    }
    if (profile_text) {
        if (const char* error = timeline.configure(profile_text)) {
            std::fprintf(stderr, "hero: %s\n", error);
            return 2;
        }
        auto enabled = [](const char* key) {
            const char* value = std::getenv(key);
            return value && std::atof(value) != 0;
        };
        const char* hero = std::getenv("HERO");
        if ((hero && std::strcmp(hero, "0") == 0) || pcie_given ||
            (o.pcie_mode != "auto" && o.pcie_mode != "dma") || enabled("HERO_PCIE_MIN1") ||
            enabled("HERO_PCIE_BALANCE") || enabled("HERO_CONTENTION") || enabled("HERO_ROUTE_TAIL_SKIP") ||
            enabled("HERO_ROUTE_RESIDENT") || enabled("HERO_FS_SLOTS") || enabled("HERO_VERIFY_DEVICE_PLAN")) {
            std::fprintf(stderr, "hero: FULCRUM_PROFILE requires DMA with no PCIe, routing or scheduler overrides\n");
            return 2;
        }
        if (timeline.lfu) {
            const char* cycle = std::getenv("HERO_SPEC_T_CYCLE");
            if (o.serve || o.resident_cpu_experts || !o.shared_expert_arena.empty() || !o.mtp.empty() ||
                (cycle && std::strcmp(cycle, "1") != 0) || enabled("HERO_ADAPT_CHECKRES")) {
                std::fprintf(stderr, "hero: LFU requires single-request, single-token decode with mapped experts. "
                                     "Use FULCRUM_CACHE=ranked for other modes.\n");
                return 2;
            }
            o.mmap_experts = true;
            o.adapt_swaps = 0;
            o.suffix_draft = 0;
            o.lookup_chain = 0;
            if (o.spec == 0) o.spec = 2;
        }
        if (o.batch || !o.layer_split.empty() || o.peer_device >= 0 || o.remote_expert_opt ||
            std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n != 0; }) ||
            o.spec < 2 || o.spec_split || o.no_pool || o.no_capture || o.no_token_graph || o.graph_only ||
            o.gpu_only_full || o.expert_profile.empty() || o.expert_cache == 0) {
            std::fprintf(stderr, "hero: FULCRUM_PROFILE requires one GPU, an expert profile and cache, "
                                 "and host-planned --spec >= 2 without --batch or --spec-split\n");
            return 2;
        }
        o.pcie_mode = "dma";
        o.pcie_frac = 0.0;
    }
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    bool split_auto = false, split_same = false;
    if (!o.layer_split.empty()) {
        int n_dev = 1;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) n_dev = 1;
        cudaGetLastError();
        auto ints = [](const std::string& str, auto& out) -> bool {
            using V = typename std::decay_t<decltype(out)>::value_type;
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back((V) std::atoll(t.c_str()));
                a = b + 1;
            }
            return !out.empty();
        };
        split_auto = o.layer_split == "auto";
        bool ok = o.serve && (split_auto || ints(o.layer_split, split_at));
        if (ok && !o.split_device.empty()) ok = ints(o.split_device, split_devs);
        else if (ok)
            for (int d = 1; d < n_dev && (split_auto || split_devs.size() < split_at.size()); ++d) split_devs.push_back(d);
        if (ok && !split_auto && split_devs.empty() && split_at.size() == 1) split_devs.push_back(0);
        split_same = ok && split_devs.size() == 1 && split_devs[0] == 0 && !split_auto;
        if (split_same && o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
            std::fprintf(stderr, "hero serve: conversation parking does not support a layer split on one GPU "
                                 "(--split-device 0); disable parking with --conversation-cache-mib 0\n");
            return 2;
        }
        if (ok && split_auto && split_devs.empty()) {
            std::fprintf(stderr, "hero generate: --layer-split auto: one GPU visible, so no split\n");
            o.layer_split.clear();
            split_auto = false;
        } else if (ok) {
            ok = (split_auto || split_at.size() == split_devs.size()) && split_devs.size() < (size_t) SplitDrive::kMax;
            for (size_t i = 0; ok && i < split_at.size(); ++i) ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && !split_same && i < split_devs.size(); ++i) {
                ok = split_devs[i] > 0 && split_devs[i] < n_dev;
                for (size_t j = 0; ok && j < i; ++j) ok = split_devs[i] != split_devs[j];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "hero generate: --layer-split K[,K2..]|auto needs --serve, rising K from 2, and one "
                                 "distinct GPU per K in --split-device (1..%d; or 0 with one K: the same GPU). K is the "
                                 "FIRST LAYER of each later GPU, not a count of layers per card: \"24,36,42\" for 4 "
                                 "GPUs, not \"24,12,6,6\" (got \"%s\")\n", n_dev - 1, o.layer_split.c_str());
            return 2;
        }
    }
    bool multi_gpu = !split_devs.empty() && !split_same;

    if (primary_device != 0 && !o.layer_split.empty()) {
        std::fprintf(stderr, "hero generate: HERO_PRIMARY_DEVICE %d is not supported with a layer split yet\n",
                     primary_device);
        return 2;
    }
    bool split_own_auto = false;
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        std::fprintf(stderr, "hero generate: --shared-expert-arena backs the resident arena and cannot be used with --mmap-experts\n");
        return 2;
    }
    if (o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.empty())) {
        std::fprintf(stderr, "hero generate: --resident-cpu-experts requires --mmap-experts and a static --expert-profile\n");
        return 2;
    }
    const bool remote_caches = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 ||
                               o.expert_cache_remote[2] > 0;

    int remote_dev[3] = {1, 2, 3};
    if (primary_device != 0) {

        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int k = 0;
        for (int d = 0; d < n_vis && k < 3; ++d)
            if (d != primary_device) remote_dev[k++] = d;
        for (; k < 3; ++k) remote_dev[k] = -1;
    }
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            std::fprintf(stderr, "hero generate: a layer split across GPUs needs --expert-profile\n");
            return 2;
        }

        const char* own_env = std::getenv("HERO_SPLIT_OWN");
        if (!o.no_prefill_borrow && !o.split_skip_if_fits && own_env != nullptr && own_env[0] != '0') {
            const char* v = std::string(own_env) == "auto" ? nullptr : own_env;
            bool own = v ? v[0] == '1' : true;

            const int64_t own_chunk = o.prefill_auto || o.prefill_chunk <= 0 ? 2048 : o.prefill_chunk;
            const int64_t reserve_mib = 160 + (own_chunk * 680) / 1024 + 96 * 4;
            std::string why;
            if (!v) {
                std::vector<int> devs = {0};
                for (const int d : split_devs) devs.push_back(d);
                for (const int d : devs) {
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { cudaGetLastError(); own = false; break; }
                    const int64_t total_mib = (int64_t) (prop.totalGlobalMem >> 20);
                    if (reserve_mib * 100 > 12 * total_mib) {
                        own = false;
                        why = "CUDA" + std::to_string(d) + " has " + std::to_string(total_mib) + " MiB";
                        break;
                    }
                }
            }
            if (own) {
                o.no_prefill_borrow = true;
                split_own_auto = true;
                std::fprintf(stderr, "hero generate: layer split: every stage keeps its own prompt buffers (~%lld MiB "
                                     "each, %lld-token chunks)%s\n", (long long) reserve_mib, (long long) own_chunk,
                             v ? " (HERO_SPLIT_OWN=1)" : "");
            } else if (!why.empty()) {
                std::fprintf(stderr, "hero generate: layer split: the prompt paths borrow from the caches (%s)\n",
                             why.c_str());
            }
        }
        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int next_free = 1;
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            while (next_free < n_vis &&
                   std::find(split_devs.begin(), split_devs.end(), next_free) != split_devs.end()) ++next_free;
            if (next_free >= n_vis) {
                std::fprintf(stderr, "hero generate: --expert-cache-remote with a layer split needs a GPU that runs no "
                                     "stage (%d visible, %zu used by the split)\n", n_vis, split_devs.size() + 1);
                return 2;
            }
            remote_dev[r] = next_free++;
        }
        std::string devs;
        for (const int d : split_devs) devs += (devs.empty() ? "" : ",") + std::to_string(d);
        std::fprintf(stderr, "hero generate: layer split across %zu GPUs: CUDA0, then CUDA%s (split %s)\n",
                     split_devs.size() + 1, devs.c_str(), o.layer_split.c_str());
    }
#if defined(HERO_USE_HIP)
    {

        std::vector<int> used{primary_device};
        if (multi_gpu) used.insert(used.end(), split_devs.begin(), split_devs.end());
        for (int r = 0; r < 3; ++r)
            if (o.expert_cache_remote[(size_t) r] > 0) used.push_back(remote_dev[r]);
        for (const int d : used) {
            if (const std::string why = hero::core::gpu_arch_problem(d); !why.empty()) {
                std::fprintf(stderr, "hero generate: %s\n", why.c_str());
                return 1;
            }
        }
    }
#endif
    if (o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.empty())) {
        o.prefill_auto = false;
        o.prefill_chunk = 2048;
    }
    if (o.tokens.empty() && o.serve) {
        o.tokens = {248045};
        o.max_new = 1;
        o.stop_eos = true;
    }
    if (o.tokens.empty()) {
        std::fprintf(stderr, "hero generate: supply --tokens or --tokens-file with token IDs from the model tokenizer\n");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        std::fprintf(stderr, "hero generate: invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us\n");
        return 2;
    }
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        std::fprintf(stderr, "hero generate: --kv must be fp16, int8, q4_0 or k8v4\n");
        return 2;
    }
    hero::core::qsa_set_kv_int8(o.kv == "int8");
    hero::core::qsa_set_kv_q4(o.kv == "q4_0");

    const char* kv_rot = std::getenv("HERO_KV_ROT");
    hero::core::qsa_set_kv_int8_rotate(kv_rot != nullptr && kv_rot[0] == '1');
    if (kv_rot != nullptr && kv_rot[0] == '1' && o.kv == "int8")
        std::fprintf(stderr, "hero generate: HERO_KV_ROT=1: INT8 K/V through the Hadamard rotation (opt-in)\n");
    hero::core::qsa_set_kv_hybrid(o.kv == "k8v4");
    if (o.kv_resident < 0) {
        std::fprintf(stderr, "hero generate: --kv-resident must be >= 0\n");
        return 2;
    }
    hero::core::qsa_set_kv_resident(o.kv_resident);

    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);
    }

    if (o.lookup_chain > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        const int chain_base = o.spec;
        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));
    }

    if (!o.adapt_every_given && o.spec >= 2 && o.adapt_every > 0) {
        const char* e = std::getenv("HERO_SPEC_ADAPT_EVERY");
        const char* w = std::getenv("HERO_SPEC_ADAPT_WARM");
        const int n = e ? std::atoi(e) : 0;
        const long long wr = w ? std::atoll(w) : 0;
        if (n > 0 && n < o.adapt_every && wr > 0) { o.adapt_warm_every = n; o.adapt_warm_rounds = wr; }
    }
    hero::core::layer_set_shared_early(!o.shared_late);
    if (!o.native_preset.empty()) {
        try {

            o.native_shards = hero::gguf_split_paths(o.native_preset);

            if (o.ple_gguf.empty() && !o.no_ple) {
                const hero::GgufModel model(o.native_shards);
                size_t at = 0;
                if (model.find("per_layer_token_embd.weight", &at) != nullptr) o.ple_gguf = o.native_shards[at];
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hero generate: --native %s: %s\n", o.native_preset.c_str(), e.what());
            return 2;
        }
        if (o.no_ple || o.ple_gguf.empty()) {
            std::fprintf(stderr, "hero generate: --native requires --ple-gguf (the PLE key is native too), and no "
                                 "shard of the model holds per_layer_token_embd.weight\n");
            return 2;
        }
        o.stream_token = true;
        o.gr_native_mmvf = true;
        o.native_bf16 = o.native_bf16_extra = true;
        o.native_ple_key = o.native_moe_combine = o.native_gdn = o.native_router = true;
        o.native_qsa = o.native_qsa_indexer = o.native_rope = o.native_ple_postops = true;
        if (o.native_head_gguf.empty()) o.native_head_gguf = o.native_preset;
        if (o.native_dense_gguf.empty()) {

            o.native_dense_gguf = o.native_shards;

            bool ple_only = false;
            try {
                hero::GgufFile pg(o.ple_gguf);
                if (const hero::MetaValue* v = pg.get("general.architecture")) ple_only = v->s == "hero-ple";
            } catch (const std::exception&) {}
            if (!ple_only &&
                std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.ple_gguf) == o.native_dense_gguf.end())
                o.native_dense_gguf.push_back(o.ple_gguf);
        }

    }
    if (o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.empty())) {
        std::fprintf(stderr, "hero generate: --logits-stride > 1 requires --max-new 1 and --dump-logits\n");
        return 2;
    }
    if (o.no_ple && !o.ple_gguf.empty()) {
        std::fprintf(stderr, "hero generate: --no-ple and --ple-gguf are mutually exclusive\n");
        return 2;
    }
    if (o.native_ple_postops && o.no_ple) {
        std::fprintf(stderr, "hero generate: --native-ple-postops requires PLE enabled\n");
        return 2;
    }
    if (!o.no_ple && o.ple_gguf.empty()) {
        std::fprintf(stderr, "hero generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation\n");
        return 2;
    }

    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "hero generate: --max-context must be below 2^31\n");
        return 2;
    }
    if (profile_text && o.prefill_until > 0 && o.prefill_until < int64_t(o.tokens.size()) - 1) {
        std::fprintf(stderr, "hero: FULCRUM_PROFILE requires prefill through the penultimate prompt token\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "hero generate: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }

    hero::kernels::RopeScaling rope_cfg;
    {
        using RST = hero::kernels::RopeScalingType;

        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "hero generate: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }

        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "hero generate: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }

        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "hero generate: --rope-scale %g must be >= 1 (it extends the context, not shrinks it)\n",
                         o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "hero generate: --rope-freq-base must be a base above 1 (0 = the model's)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "hero generate: invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)\n");
            return 2;
        }
    }
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0 || std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                           [](int slots) { return slots < 0; }) ||
        (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0) ||
        (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)) {
        std::fprintf(stderr, "hero generate: invalid sampling or resource parameter\n");
        return 2;
    }
    if (o.expert_cache_remote_placement != "stripe" && o.expert_cache_remote_placement != "layer") {
        std::fprintf(stderr, "hero generate: --expert-cache-remote-placement must be stripe or layer\n");
        return 2;
    }
    if (o.remote_expert_opt && !o.serve) {
        std::fprintf(stderr, "hero generate: --remote-expert-opt requires --serve\n");
        return 2;
    }

    if (o.peer_device >= 1 && (!o.layer_split.empty() || o.expert_cache_remote[0] > 0)) {
        std::fprintf(stderr, "hero generate: --peer-device cannot be combined with %s\n",
                     !o.layer_split.empty() ? "--layer-split (use one or the other)"
                                            : "--expert-cache-device1..3 (the peer tier already caches experts there)");
        return 2;
    }

    if (o.native_flash_attn_short && o.max_context > 256) {
        std::fprintf(stderr, "hero generate: --native-flash-attn-short requires --max-context <=256\n");
        return 2;
    }
    if (o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages)) {
        std::fprintf(stderr, "hero generate: --native-flash-attn-short requires the normal decode loop for status validation\n");
        return 2;
    }

    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        std::fprintf(stderr, "hero generate: --gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them without --layer-split\n");
        return 2;
    }
    if (!o.native_head_gguf.empty()) {
        try {
            o.native_head_shards = o.native_head_gguf == o.native_preset ? o.native_shards
                                                                         : hero::gguf_split_paths(o.native_head_gguf);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hero generate: --native-head-gguf %s: %s\n", o.native_head_gguf.c_str(), e.what());
            return 2;
        }
    }
    if (o.native_ple_key && (o.native_dense_gguf.empty() || o.no_ple)) {
        std::fprintf(stderr, "hero generate: --native-ple-key requires PLE and --native-dense-gguf\n");
        return 2;
    }
    if (o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.empty())) {
        std::fprintf(stderr, "hero generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches\n");
        return 2;
    }

    hero::kernels::cpu::expert_set_oracle_q8_0(o.cpu_oracle_q8_0);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86) || defined(HERO_GPU_METAL)

    const char* isa_floor = hero::kernels::cpu::isa_floor_build();
#if defined(HERO_GPU_METAL)
    hero::metal_engine::set_model_shard(o.native_preset.c_str());
    o.mmap_experts = true;
    if (false) {
#else
    if (!hero::kernels::cpu::cpu_avx2_ok() && isa_floor[0] == '\0') {
#endif
        std::fprintf(stderr, "hero generate: this CPU (%s) does not support AVX2 with FMA and F16C, which this engine's "
                             "CPU expert kernels need; HERO runs on Intel Haswell (2013), AMD Zen (2017) or newer. "
                             "Older CPUs are EXPERIMENTAL and slow: setup compiles an engine for them on this PC "
                             "(HERO_ISA_FLOOR, see \"Older CPUs\" in docs/INSTALL.md)\n",
                     hero::kernels::cpu::cpu_name().c_str());
        return 2;
    }
    if (isa_floor[0] != '\0') {
        const bool avx_floor = std::strcmp(isa_floor, "avx") == 0;
        if (avx_floor ? !hero::kernels::cpu::cpu_avx1_ok() : !hero::kernels::cpu::cpu_sse42_ok()) {
            std::fprintf(stderr, "hero generate: this engine is the older-CPU build for %s, which this CPU (%s) does "
                                 "not have%s\n", avx_floor ? "AVX" : "SSE4.2 with POPCNT",
                         hero::kernels::cpu::cpu_name().c_str(),
                         avx_floor ? "; compile it with HERO_ISA_FLOOR=none" : "");
            return 2;
        }
        if (!hero::kernels::cpu::cpu_avx2_ok())
            std::fprintf(stderr, "hero generate: EXPERIMENTAL older-CPU build (ggml-cpu for %s): this CPU has no AVX2, "
                                 "so the CPU's experts run on ggml-cpu's kernels - expect it to be slow\n", isa_floor);
        else
            std::fprintf(stderr, "hero generate: this is the older-CPU build (ggml-cpu for %s); this CPU has AVX2, "
                                 "and the normal build is faster on it\n", isa_floor);
    }

#else
    if (o.cpu_oracle_q8_0) {
        std::fprintf(stderr, "hero generate: --cpu-oracle-q8-0 is the x86 Q8_0 activation contract; this CPU uses the "
                             "scalar quantizer\n");
        return 2;
    }
#endif

    std::string err;
    if (!o.native_head_gguf.empty() && !o.stream_token) {
        std::fprintf(stderr, "--native-head-gguf requires --stream-token\n");
        return 2;
    }

    {
        const hero::core::ModelGeometry g0;
        if (!hero::kernels::cpu::expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }

        const auto& lay = hero::kernels::cpu::expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (!hero::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
                std::fprintf(stderr, "hero generate: layer %lld's experts are %s/%s (ggml types %d/%d), which this "
                                     "engine has no GPU kernels for\n", (long long) l,
                             hero::ggml_type_name((uint32_t) f.gu_type), hero::ggml_type_name((uint32_t) f.d_type),
                             f.gu_type, f.d_type);
                return 1;
            }
#if defined(HERO_PREFILL_MMQ)

            (void) hero::prefill::mmq::supported(f.gu_type);
            (void) hero::prefill::mmq::supported(f.d_type);
#endif
        }

        if (hero::kernels::cpu::hadamard_spec().any()) {
            std::fprintf(stderr, "hero generate: APR pack: Hadamard-folded experts (block %d)\n",
                         hero::kernels::cpu::hadamard_spec().block);
#if defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)
            int dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                std::string arch(p.gcnArchName);
                if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
                if (arch != "gfx1151")
                    std::fprintf(stderr, "hero generate: warning: Hadamard-folded experts are validated end to end "
                                         "on gfx1151 among AMD GPUs, not yet on %s\n", arch.c_str());
            } else {
                (void) cudaGetLastError();
            }
#endif
        }
    }
    const bool native_pack = hero::kernels::cpu::expert_layout().native;
    if (profile_text && !native_pack) {
        std::fprintf(stderr, "hero: FULCRUM_PROFILE requires a native expert pack\n");
        return 2;
    }

    const int64_t slot_guard = native_pack ? (int64_t) hero::prefill::Prefill::slot_guard_bytes() : 0;

    if (primary_device != 0) {
        int n_vis = 0;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || primary_device >= n_vis) {
            cudaGetLastError();
            std::fprintf(stderr, "hero generate: HERO_PRIMARY_DEVICE=%d: no such visible device (%d visible)\n",
                         primary_device, n_vis);
            return 2;
        }
        if (cudaSetDevice(primary_device) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: HERO_PRIMARY_DEVICE=%d: cudaSetDevice failed: %s\n",
                         primary_device, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::fprintf(stderr, "hero generate: primary device from HERO_PRIMARY_DEVICE: CUDA%d\n", primary_device);
    }

    const bool nib_asked = nib::config().on || nib::config().error.rfind("HERO_EXPERT_NIBBLE=", 0) == 0;
    const int64_t nib_chunk_asked = o.prefill_chunk;
    if (nib_asked) {
        std::string why = nibble_refusal(o);
        if (why.empty()) {
            nib::set_layers(nib::plan_layers(hero::kernels::cpu::expert_layout(), why));
            if (why.empty() && !nib::any_on())
                why = "no layer of this pack is IQ2_S / IQ3_XXS / IQ3_S at 2560 x 640 among HERO_EXPERT_NIBBLE_FMTS "
                      "and outside HERO_EXPERT_NIBBLE_SKIP";
            if (why.empty()) (void) hero::prefill::Prefill::nibble_prompt_check(why);
        }
        if (!why.empty()) {

            std::fprintf(stderr, "hero generate: WARNING: HERO_EXPERT_NIBBLE is off for this start: %s; the expert slots "
                                 "stay GGUF blocks\n", why.c_str());
            nib::set_layers({});
        } else {
            o.adapt_swaps = 0;
            o.peer_adapt_swaps = 0;
            const auto& lay = hero::kernels::cpu::expert_layout();
            int64_t n_on = 0, by_fmt[3] = {0, 0, 0};
            uint64_t more = 0;
            for (int64_t l = 0; l < lay.n_layers; ++l) {
                const nib::LayerVram& v = nib::layer(l);
                if (!v.on) continue;
                ++n_on;
                ++by_fmt[v.gu_type == nib::kIQ2_S ? 0 : v.gu_type == nib::kIQ3_XXS ? 1 : 2];
                more += (v.slot_bytes - (v.raw_bytes + 255) / 256 * 256) * (uint64_t) lay.n_expert;
            }
            std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: %lld of %lld layers keep their gate/up experts as 4-bit "
                                 "codes in VRAM (IQ2_S %lld, IQ3_XXS %lld, IQ3_S %lld), %.2f GiB more VRAM than their GGUF "
                                 "blobs for all %lld experts of each; the adaptive tier is off (--adapt-swaps 0)%s\n",
                         (long long) n_on, (long long) lay.n_layers, (long long) by_fmt[0], (long long) by_fmt[1],
                         (long long) by_fmt[2], (double) more / 1073741824.0, (long long) lay.n_expert,
                         nib::config().recheck ? "; HERO_EXPERT_NIBBLE_RECHECK: every slot's hash after each request" : "");
        }
    }

    const char* early_env = std::getenv("HERO_EARLY_REMOTE_CONTEXTS");
    const bool early_remote = early_env && early_env[0] == '1';
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && (r == 0 || early_remote)) {

        double free_gib = 0;
        if (!hero::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }

    if (o.pcie_frac < 0.0) {
        const auto& lay0 = hero::kernels::cpu::expert_layout();
        const bool nvfp4_pack = native_pack && !lay0.fmt.empty() && lay0.fmt[0].gu_type == 40;
        const char* pfd = std::getenv("HERO_PCIE_FRAC_DEFAULT");
        const bool pf_old = pfd != nullptr && std::strcmp(pfd, "old") == 0;

        const double base = hero::pcie_start_frac(nvfp4_pack, native_pack, pcie_share_gfx12_default(), pf_old, hero::qwen_defaults_026());
        std::string bursts;
#if !defined(HERO_USE_HIP) && defined(_WIN32)

        const char* pac = std::getenv("HERO_PCIE_AUTO_CANON");
        const bool pf_old_canon = pf_old || !(pac != nullptr && pac[0] == '1');
#elif !defined(HERO_USE_HIP)
        const bool pf_old_canon = pf_old;
#else
        const bool pf_old_canon = true;
#endif

        const double bw = (native_pack || !pf_old_canon) ? probe_pcie_h2d_gbps(&bursts) : -1.0;
        if (!native_pack && !(bw > 0.0)) {
            o.pcie_frac = base;
        } else if (!native_pack) {
            o.pcie_frac = base;
            std::fprintf(stderr, "hero generate: PCIe probe: %.1f GB/s host->device (best of %s); the canonical pack "
                                 "starts at pcie_frac %.2f and refines it from the CPU pool's speed\n", bw, bursts.c_str(), base);
#if !defined(HERO_USE_HIP)
            o.pcie_frac_auto = o.layer_split.empty();
            o.pcie_probe_gbps = bw;
#endif
        } else if (bw > 0.0) {
            o.pcie_frac = fulcrum::pcie_frac_for_gbps(bw, base);
            std::fprintf(stderr, "hero generate: PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac %.2f "
                                 "(default %.2f)\n", bw, bursts.c_str(), o.pcie_frac, base);

            o.pcie_frac_auto = (o.layer_split.empty() || pcie_auto_split_ok()) && !pf_old &&
                               (decode_defaults_arch_ok() || pcie_auto_fork_arch_ok());
            o.pcie_probe_gbps = bw;
        } else {
            o.pcie_frac = base;
            std::fprintf(stderr, "hero generate: PCIe probe failed -> pcie_frac default %.2f\n", base);
        }
    }

    auto env_on = [](const char* name) {
        const char* e = std::getenv(name);
        return e != nullptr && std::strcmp(e, "1") == 0;
    };
    auto split_policy = [&]() {
        const char* e = std::getenv("HERO");
        return fulcrum::SchedulingOptions{
            .explicit_share = pcie_given,
            .native_pack = native_pack,
            .multi_gpu = multi_gpu,
            .batched = o.batch > 0,
            .timeline = e == nullptr || std::strcmp(e, "0") != 0,
            .measured = env_on("HERO_PCIE_BALANCE"),
            .contention = env_on("HERO_CONTENTION")
        }.policy();
    };
    auto bind_scheduler = [&](hero::core::Verifier& verifier, hero::core::PcieModel& pm) {
        if (profile_text) {
            verifier.set_always_publish(true);
            return;
        }
        const auto policy = split_policy();
        if (policy == fulcrum::SplitPolicy::Fixed) return;
        pm.configure(policy);
        verifier.set_pcie_balance(&pm);
        if (pm.hero) std::fprintf(stderr, "hero generate: HERO: the HERO Timeline-Aware split per layer%s\n",
                                  pm.hero_contention ? " (with the DRAM contention term)" : "");
    };

    if (!native_pack) {

        if (!hero::kernels::cpu::cpu_features().usable()) {
            std::error_code ec;
            const std::filesystem::path pk(o.pack);
            std::fprintf(stderr, "hero generate: %s has no native_experts.txt, so it is read as the canonical Q2_0 "
                                 "pack, whose CPU kernel needs AVX-512.\n"
                                 "        An NVFP4, i-quant or Unsloth pack has that file in the folder given as --pack "
                                 "and runs on an AVX2 CPU as well;\n",
                         o.pack.c_str());
            if (std::filesystem::exists(pk / "pack" / "native_experts.txt", ec))
                std::fprintf(stderr, "        it is in %s: use that folder as --pack.\n", (pk / "pack").generic_string().c_str());
            else
                std::fprintf(stderr, "        if this is one of those packs, the folder is incomplete or the wrong one "
                                     "(setup writes it; run setup again).\n");
        }
        hero::kernels::cpu::cpu_require_expert_support();
    } else if (!hero::kernels::cpu::cpu_avx512_ok())
        std::fprintf(stderr, "hero generate: this CPU has no AVX-512: the expert kernels run on %s "
                             "(multi-token for the i-quant gate/up rows)\n",
                     !hero::kernels::cpu::cpu_avx2_ok()
                         ? (hero::kernels::cpu::cpu_avx1_ok() && std::getenv("HERO_NO_IQ128") == nullptr
                            ? "AVX1 128-bit (iq_avx1, the older-CPU build)"
                            : "ggml-cpu vec_dot (no AVX2: the older-CPU build)")
                     : std::getenv("HERO_NO_IQ256") == nullptr ? "AVX-2" : "ggml-cpu vec_dot (HERO_NO_IQ256 set)");

    hero::core::ModelGeometry g;
    int64_t K = g.n_expert_used;

    {

        std::string gguf_rope_type;
        double gguf_rope_base = 0, gguf_rope_factor = 0, gguf_rope_orig_ctx = 0;
        if (!o.native_preset.empty()) {

            try {
                hero::GgufFile model_gguf(o.native_shards.front());
                std::string gerr;
                if (!hero::core::geometry_from_gguf(model_gguf, g, K, gerr)) {
                    std::fprintf(stderr, "hero generate: %s\n", gerr.c_str());
                    return 1;
                }
                const std::string mismatch = hero::core::compiled_geometry_mismatch(g);
                if (!mismatch.empty()) {
                    std::fprintf(stderr, "hero generate: %s: %s\n", o.native_preset.c_str(), mismatch.c_str());
                    return 1;
                }
                const std::string p = std::string(hero::model_family_arch(g.family)) + ".";
                if (const hero::MetaValue* v = model_gguf.get(p + "rope.freq_base")) gguf_rope_base = v->num();
                if (const hero::MetaValue* v = model_gguf.get(p + "rope.scaling.type")) gguf_rope_type = v->s;
                if (const hero::MetaValue* v = model_gguf.get(p + "rope.scaling.factor")) gguf_rope_factor = v->num();
                if (const hero::MetaValue* v = model_gguf.get(p + "rope.scaling.original_context_length"))
                    gguf_rope_orig_ctx = v->num();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hero generate: reading the model's geometry from %s: %s\n",
                             o.native_preset.c_str(), e.what());
                return 1;
            }
        }
        using RST = hero::kernels::RopeScalingType;
        if (!o.rope_scaling.empty()) {

            if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
            else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
            else rope_cfg.type = RST::None;
        } else if (!gguf_rope_type.empty()) {
            if (gguf_rope_type == "linear") rope_cfg.type = RST::Linear;
            else if (gguf_rope_type == "yarn") rope_cfg.type = RST::YaRN;
            else if (gguf_rope_type != "none") {
                std::fprintf(stderr, "hero generate: %s carries rope.scaling.type '%s' - none, linear or yarn only\n",
                             o.native_preset.c_str(), gguf_rope_type.c_str());
                return 2;
            }
        }
        if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;
        else if (gguf_rope_factor > 1.0) rope_cfg.factor = gguf_rope_factor;
        if (o.rope_freq_base > 0) rope_cfg.freq_base = o.rope_freq_base;
        else if (gguf_rope_base > 1.0) rope_cfg.freq_base = gguf_rope_base;
        if (o.yarn_orig_ctx > 0) rope_cfg.orig_ctx = o.yarn_orig_ctx;
        else if (gguf_rope_orig_ctx >= 1) rope_cfg.orig_ctx = gguf_rope_orig_ctx;
        rope_cfg.freq_scale_in = o.rope_freq_scale;
        rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor
                                                     : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
        rope_cfg.attn_factor = o.yarn_attn_factor;
        rope_cfg.beta_fast = o.yarn_beta_fast;
        rope_cfg.beta_slow = o.yarn_beta_slow;
        if (rope_cfg.type == RST::None) {

            const bool knobs = o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0 ||
                               o.yarn_attn_factor != 1.0;
            const double base = rope_cfg.freq_base;
            rope_cfg = hero::kernels::RopeScaling{};
            rope_cfg.freq_base = base;
            if (knobs)
                std::fprintf(stderr, "hero generate: note: no rope scaling is active (none), so --rope-scale, "
                                     "--rope-freq-scale and the --yarn-* knobs have no effect\n");
        }

        if (const char* why = hero::kernels::rope_scaling_invalid(rope_cfg)) {
            std::fprintf(stderr, "hero generate: invalid rope scaling configuration: %s (type %s, factor %g, "
                                 "freq_scale %g, base %g, original context %g)\n",
                         why, rope_cfg.type == RST::YaRN ? "yarn" : rope_cfg.type == RST::Linear ? "linear" : "none",
                         rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.orig_ctx);
            return 2;
        }
        hero::kernels::rope_scaling_set(rope_cfg);
        if (rope_cfg.type != RST::None) {
            const char* tn = rope_cfg.type == RST::YaRN ? "yarn" : "linear";
            std::fprintf(stderr,
                         "hero generate: rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), "
                         "--max-context %lld against a trained context of %.0f\n",
                         tn, rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.mscale(),
                         (long long) o.max_context, rope_cfg.orig_ctx);
            if ((double) o.max_context <= rope_cfg.orig_ctx)
                std::fprintf(stderr,
                             "hero generate: note: the context is within the trained %.0f - no position needs the "
                             "extension, and the resolved scaling still applies to every angle\n",
                             rope_cfg.orig_ctx);

            if (rope_cfg.mscale() != 1.0)
                std::fprintf(stderr,
                             "hero generate: note: the %s magnitude correction scales cos and sin by %.6f "
                             "at every position\n",
                             rope_cfg.type == RST::YaRN ? "YaRN" : "--yarn-attn-factor", rope_cfg.mscale());
        }
    }
    hero::core::NativeEmbed native_embed;
    if (native_pack) {
        if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||
            (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "hero generate: %s is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) "
                                 "and --prefill CHUNK\n", o.pack.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.embd_gguf.empty() ? o.native_shards : std::vector<std::string>{o.embd_gguf}, g.n_embd,
                               g.n_vocab, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        hero::core::set_native_embed(&native_embed);
        std::fprintf(stderr, "hero generate: native pack: %s experts (largest blob %.2f MB), token embedding "
                             "%s %s (%.0f MiB, %.1f s)\n",
                     o.pack.c_str(), (double) hero::kernels::cpu::expert_layout().max_blob / 1e6,
                     hero::ggml_type_name((uint32_t) native_embed.type()),
                     native_embed.in_vram() ? "in VRAM" : "in mapped host memory",
                     (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count());
    }

    std::set<std::string> skip;
    if (!o.keep_canonical) {
        if (!o.native_dense_gguf.empty() &&
            !hero::core::NativeDense::served_names(o.native_dense_gguf, o.native_ple_key, skip, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        if (!o.native_head_gguf.empty()) skip.insert("output.weight");

        if (!native_pack) skip.erase("blk.1.ple_key.weight");

        if (native_pack && !hero::core::NativeDense::keep_unquantized_ple_key(o.pack, skip, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        if (native_pack) skip.insert("token_embd.weight");

        if (!o.native_dense_gguf.empty() && !multi_gpu && hero::core::NativeDense::hc_q8_requested())
            hero::core::NativeDense::add_hc_skip(o.pack, skip);
    }

    const std::set<std::string> skip_base = skip;

    const bool trim_asked = o.trim_stage_weights || [] {
        const char* v = std::getenv("HERO_STAGE_TRIM");
        return v != nullptr && v[0] != 0 && std::string(v) != "0";
    }();

    const bool stage_trim = trim_asked && multi_gpu && !split_auto && !split_at.empty();
    if (o.trim_stage_weights && !multi_gpu)
        std::fprintf(stderr, "hero generate: --trim-stage-weights needs a layer split across GPUs (ignored)\n");

    const bool late_weights = trim_asked && multi_gpu && split_auto;

    auto add_foreign = [&](int64_t lb, int64_t le, std::set<std::string>& out, bool keep_routers) {
        std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb");
        if (!f) return;
        char line[1024], name[256];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
            const std::string n = name;
            if (n.rfind("blk.", 0) != 0 || n.find("ple") != std::string::npos) continue;
            if (keep_routers && n.ends_with(".ffn_gate_inp.weight")) continue;
            const int64_t l = std::atoll(name + 4);
            if (l < lb || l >= le) out.insert(n);
        }
        std::fclose(f);
    };
    if (stage_trim) {
        add_foreign(0, split_at[0], skip, o.mmap_experts);
        hero::core::NativeDense::set_layer_range(0, (int) split_at[0]);
        std::fprintf(stderr, "hero generate: layer split: CUDA0 loads the dense weights of layers 0-%lld only\n",
                     (long long) split_at[0] - 1);
    }

    const bool hc_req8_env = std::getenv("HERO_HC_REQ8") != nullptr && std::atoi(std::getenv("HERO_HC_REQ8")) != 0;
    if (hc_req8_env && multi_gpu)
        std::fprintf(stderr, "hero generate: WARNING: HERO_HC_REQ8 does not support a layer split yet - the BF16 "
                             "projections are used\n");
    const bool hc_q8 = hc_req8_env && !multi_gpu;
    if (hc_q8) hero::core::WeightTable::hc_q8_names(g.n_layers, skip);
    uint64_t pool_bytes = 0;
    if (!hero::core::WeightTable::pool_bytes(o.pack, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "hero generate: %s\n", err.c_str());
        return 1;
    }
    void* arena = nullptr;
    if (const cudaError_t ce = cudaMalloc(&arena, pool_bytes); ce != cudaSuccess) {

        cudaGetLastError();
#if (defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)) && !defined(_WIN32)

        {
            int n_hip = 0;
            if ((cudaGetDeviceCount(&n_hip) != cudaSuccess || n_hip < 1) && ::access("/dev/kfd", F_OK) == 0 &&
                ::access("/dev/kfd", R_OK | W_OK) != 0) {
                cudaGetLastError();
                std::fprintf(stderr, "hero generate: no GPU is visible (%s) and this user cannot open /dev/kfd "
                                     "(permission denied): it is not another program holding the GPU. Add your user to "
                                     "the render and video groups - sudo usermod -aG render,video $USER - then log out "
                                     "and in again\n", cudaGetErrorString(ce));
                return 1;
            }
        }
#endif
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "hero generate: cudaMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them\n",
                     (unsigned long long) pool_bytes, cudaGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        {
            std::vector<int> report_devs;
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess) report_devs.push_back(cur); else (void) cudaGetLastError();
            for (const int d : split_devs) report_devs.push_back(d);
            print_startup_gpu_report(report_devs);
        }
        return 1;
    }
    mem_mark("the CUDA context and the weight arena");
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    hero::core::WeightTable wt;
    if (!wt.load(o.pack, arena, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "hero generate: %s\n", err.c_str());
        return 1;
    }
    if (hc_q8) {
        uint64_t qb = 0;
        if (!wt.load_hc_q8(o.pack, qb, err)) { std::fprintf(stderr, "hero generate: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "hero generate: HERO_HC_REQ8: hyper-connection projections as int8 + fp32/32 scales, "
                             "%llu MiB\n", (unsigned long long) (qb >> 20));
    }
    std::fprintf(stderr, "hero generate: %llu MiB of weights loaded from %s in %.1f s (%zu canonical tensors "
                         "skipped: served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), o.pack.c_str(), load_s(), skip.size());
    mem_mark("the pack weights");

    hero::core::NativeDense native_dense;
    if (!o.native_dense_gguf.empty()) {
        if (!native_dense.load(o.native_dense_gguf, wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "hero generate: native dense projections: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: %zu native projection matrices, %.2f MiB of weights, in %.1f s\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }

    hero::kernels::gr_set_fp32_activations(o.gr_fp32_activations);
    hero::kernels::gr_set_native_mmvf(o.gr_native_mmvf);

    hero::core::layer_set_fast_attn(!o.no_fast_attn);
    hero::core::layer_set_publish_kernel(!o.no_publish_kernel);
    hero::core::layer_set_fused_gdn(!o.no_fused_gdn);
    hero::core::layer_set_fast_select(!o.no_fast_select);
    hero::core::layer_set_fused_gr(o.gr_native_mmvf && !o.no_fused_gr && !o.gpu_stages && o.dump_layers.empty() &&
                                     o.dump_halves.empty() && !o.stage_timing);
    hero::core::layer_set_native_bf16(o.native_bf16);
    hero::core::layer_set_native_flash_attn_short(o.native_flash_attn_short);
    hero::kernels::ple_set_native_bf16(o.native_bf16_extra);
    hero::kernels::shared_expert_set_native_bf16(o.native_bf16_extra);
    hero::kernels::native_moe_combine_set_enabled(o.native_moe_combine);
    hero::kernels::native_gdn_set_enabled(o.native_gdn);
    hero::kernels::native_router_set_enabled(o.native_router);
    hero::kernels::native_qsa_set_enabled(o.native_qsa);
    hero::kernels::native_qsa_indexer_set_enabled(o.native_qsa_indexer);
    hero::kernels::native_rope_set_enabled(o.native_rope);

    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            std::fprintf(stderr, "hero generate: cannot allocate the image position table\n");
            return 1;
        }
        hero::kernels::mrope_table_set(d_mrope);
    }
    hero::kernels::ple_set_native_postops(o.native_ple_postops);

    std::string cvec_summary = "0";
    uint64_t cvec_digest = 0;
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!load_control_vectors(o, g, cvec_summary, cvec_digest, ce)) {
            std::fprintf(stderr, "hero generate: control vector: %s\n", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "hero generate: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    hero::core::SessionState ss;
    void* sbuf = nullptr;

    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "hero generate: cannot create the main stream\n");
        return 1;
    }
    void* const main_cs = (void*) main_stream;

    const uint64_t half_stride = (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc +
                                 (uint64_t) g.n_head * g.head_dim +
                                 (uint64_t) 5 * g.n_head_kv * g.head_dim + 8;
    std::FILE* half_dump = nullptr;
    float* half_stage = nullptr;
    if (!o.dump_halves.empty()) {
        half_dump = std::fopen(o.dump_halves.c_str(), "wb");
        if (half_dump == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.dump_halves.c_str());
            return 1;
        }
        const size_t n = (size_t) g.n_layers * (size_t) half_stride;
        if (cudaHostAlloc((void**) &half_stage, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: cannot pin the half-dump staging buffer\n");
            return 1;
        }
        ss.block.dump = half_stage;
    }

    hero::core::Doorbell db;
    if (hero::core::doorbell_init(g, K, db) == 0) {
        std::fprintf(stderr, "hero generate: doorbell_init failed\n");
        return 1;
    }
    ss.db = &db;

    hero::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host((size_t) hero::kernels::NG_N_EMBD);
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    if (!o.ple_gguf.empty()) {
        hero::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "mmap" || o.ple_io == "ram" ? hero::kernels::PleIo::Mmap : hero::kernels::PleIo::Direct;
        pio.lock = o.ple_io == "ram";
        const auto tpl = Clock::now();
        pio.max_inflight = (uint32_t) o.ple_inflight;
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        pio.io_thread = !o.ple_sync_submit;

        {
            const char* ka = std::getenv("HERO_SSD_KEEPALIVE");
            const char* kw = std::getenv("HERO_SSD_KEEPALIVE_WINDOW");
            pio.keepalive_ms = ka != nullptr && *ka ? std::clamp(std::atof(ka), 0.0, 10000.0) : 100.0;
            pio.keepalive_window_s = kw != nullptr && *kw ? std::clamp(std::atof(kw), 1.0, 86400.0) : 60.0;
            if (pio.mode != hero::kernels::PleIo::Direct || !pio.io_thread) pio.keepalive_ms = 0;
        }
        if (!ple_table.open(o.ple_gguf, err, pio)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }

        bool ple_auto_ram = false;
        if (pio.mode == hero::kernels::PleIo::Direct && !o.ple_io_explicit) {
            const hero::kernels::PleIoOptions direct_pio = pio;
            const char* auto_ram = std::getenv("HERO_PLE_AUTO_RAM");
            const bool allowed = hero::core::ple_auto_ram_allowed(auto_ram, hero::qwen_defaults_026());
            const uint64_t need = ple_table.table_bytes();
            const auto available = hero::core::available_host_bytes();
            uint64_t experts_ram = 0;
            {
                const auto& elay = hero::kernels::cpu::expert_layout();
                for (int64_t l = 0; l < elay.n_layers; ++l)
                    experts_ram += elay.blob_bytes(l) * (uint64_t) elay.n_expert;
            }
            if (allowed && need > 0 && hero::core::ple_resident_admit(available, need, experts_ram, 8ull << 30)) {
                ple_table.close();
                pio.mode = hero::kernels::PleIo::Mmap;
                pio.lock = true;
                pio.keepalive_ms = 0;
                std::string ram_err;
                if (ple_table.open(o.ple_gguf, ram_err, pio)) {
                    ple_auto_ram = true;
                    std::fprintf(stderr, "hero generate: --ple-io ram chosen by the residency policy (the table is "
                                         "%.1f GiB, the expert arena still to fill %.1f GiB and %.1f GiB of RAM is available; "
                                         "HERO_PLE_AUTO_RAM=0 keeps the direct reads, --ple-io direct forces them)\n",
                                 (double) need / (1ull << 30), (double) experts_ram / (1ull << 30),
                                 (double) *available / (1ull << 30));
                } else {

                    std::fprintf(stderr, "hero generate: resident PLE table failed (%s); keeping direct reads\n",
                                 ram_err.c_str());
                    pio = direct_pio;
                    if (!ple_table.open(o.ple_gguf, err, pio)) {
                        std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                        return 1;
                    }
                }
            }
        }

        if (pio.mode == hero::kernels::PleIo::Direct && std::getenv("HERO_PLE_PROBE") == nullptr) {
            constexpr double kSlowRowsPerS = 15000.0;
            const double rps = ple_direct_rows_per_s(ple_table);
            if (rps >= kSlowRowsPerS)
                std::fprintf(stderr, "hero generate: PLE direct read probe: %.0f rows/s (fine)\n", rps);
            if (rps > 0 && rps < kSlowRowsPerS) {

                bool auto_mmap = !o.ple_io_explicit;
                if (const char* am = std::getenv("HERO_PLE_AUTO_MMAP"); am == nullptr || std::atoi(am) == 0) auto_mmap = false;
                if (auto_mmap) {
                    std::fprintf(stderr, "hero generate: --ple-io direct measures slow here (%.0f rows/s, about %.0f MB/s of "
                                         "random 4 KiB reads): using --ple-io mmap instead (the OS file cache holds the pages; "
                                         "--ple-io direct forces the old mode, --ple-io ram keeps the table in RAM)\n",
                                 rps, rps * 4096.0 / 1e6);
                    ple_table.close();
                    pio.mode = hero::kernels::PleIo::Mmap;
                    pio.keepalive_ms = 0;
                    if (!ple_table.open(o.ple_gguf, err, pio)) {
                        std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                        return 1;
                    }
                } else {
                    std::fprintf(stderr, "hero generate: WARNING: --ple-io direct measures slow here (%.0f rows/s, about %.0f "
                                         "MB/s of random 4 KiB reads): a prompt can spend minutes reading layer 1 and trip the "
                                         "stall watchdog (#1425, #1629). --ple-io mmap was 40-100x faster on some DRAM-less NVMe drives but 7x slower on a SATA SSD (#2040), so it is not chosen for you; "
                                         "--ple-io ram needs the RAM for the table%s\n", rps, rps * 4096.0 / 1e6,
                                 o.ple_io_explicit ? "" : " (kept direct: pass --ple-io mmap or --ple-io ram to change it; in a config file's \"args\" they are two entries: \"--ple-io\", \"mmap\")");
                }
            }
        }
#if !defined(_WIN32)
        if (pio.mode == hero::kernels::PleIo::Direct) {

            std::string dev;
            if (!under_wddm() && on_rotational_disk(o.ple_gguf, dev) == 1)
                std::fprintf(stderr, "hero generate: WARNING: the n-gram table (%s) is on a rotational disk (%s): "
                                     "--ple-io direct reads it at random and can stall a prompt for minutes (#605). "
                                     "--ple-io ram (it then needs RAM for the table) or the model on an SSD is "
                                     "recommended\n", o.ple_gguf.c_str(), dev.c_str());
        }
#endif
        if (pio.lock)
            std::fprintf(stderr, "hero generate: PLE table %s (%s) in %.1f s\n",
                         ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                         ple_auto_ram ? "--ple-io ram chosen by the residency policy" : "--ple-io ram",
                         std::chrono::duration<double>(Clock::now() - tpl).count());
        if (pio.keepalive_ms > 0)
            std::fprintf(stderr, "hero generate: the SSD is kept awake while rows are read: one page of the table after "
                                 "%.0f ms without a read, until %.0f s after the last request "
                                 "(HERO_SSD_KEEPALIVE=0 turns it off)\n", pio.keepalive_ms, pio.keepalive_window_s);
        else if (pio.mode == hero::kernels::PleIo::Direct)
            std::fprintf(stderr, "hero generate: SSD keep-alive off: the SSD may fall asleep between reads\n");
        const hero::core::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const hero::core::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const hero::core::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const hero::core::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const hero::core::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const hero::core::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "hero generate: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return 1;
        }

        if (!wk->quantized()) {

            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (o.native_ple_key && wk->quantized()) {
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                     wk->native_type != 8) || !wk->native_q8_1) {
                std::fprintf(stderr, "hero generate: native PLE key is absent or incompatible\n");
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;

        const bool f16 = wc->kind == hero::core::WeightKind::F16InF32 ||
                         (wc->kind == hero::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            std::fprintf(stderr, "hero generate: blk.1.ple_conv1d.weight is not stored as F16 (pack index kind %d, "
                                 "%llu B for %lld values); the PLE conv1d kernel reads F16 - repack with "
                                 "tools/iq_pack.py\n",
                         (int) wc->kind, (unsigned long long) wc->bytes, (long long) wc->elements);
            return 1;
        }
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        ss.ple.consts = hero::kernels::ple_artifact_consts();
        if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;

        ss.ple.emb_host = ple_emb_host.data();
        if (cudaMalloc((void**) &ple_emb_dev, (size_t) hero::kernels::NG_N_EMBD * 4) != cudaSuccess ||
            cudaMalloc((void**) &ple_scratch, hero::core::ple_run_scratch_bytes()) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: the PLE buffers failed\n");
            return 1;
        }
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
    } else {
        std::fprintf(stderr,
                     "hero generate: PLE OFF by explicit --no-ple diagnostic request.\n"
                     "  The tokens below are NOT this model's; this is only useful for A/B measurement.\n");
    }

    float* d_parts = nullptr;
    if (cudaMalloc(&d_parts, (size_t) K * g.n_embd * 4) != cudaSuccess ||
        cudaMemset(d_parts, 0, (size_t) K * g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "hero generate: the parts buffer failed\n");
        return 1;
    }

    if (multi_gpu && split_auto && o.split_skip_if_fits) {
        std::vector<std::pair<int32_t, int32_t>> prof;
        int64_t pslots = 0;
        std::string perr;
        const bool remote = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        if (remote || o.expert_profile.empty() ||
            !hero::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, prof, pslots, perr)) {
            std::fprintf(stderr, "hero generate: --split-skip-if-fits: %s; the split stays\n",
                         remote ? "remote expert caches are in use" : perr.empty() ? "no expert profile" : perr.c_str());
        } else {
            const auto& lay = hero::kernels::cpu::expert_layout();
            int64_t pairs_bytes = 0;
            for (const auto& pr : prof)
                pairs_bytes += native_pack ? hero::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard)
                                           : (int64_t) lay.max_blob;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const int64_t session = (int64_t) hero::core::session_bytes(g, o.max_context, K, 0, g.n_layers);
            const int64_t held_back = session + (((int64_t) o.vram_reserve_mib + 1000 + 96) << 20);
            const int64_t room = (int64_t) fb - held_back;
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, 0);
            if (pairs_bytes <= room) {
                std::fprintf(stderr, "hero generate: layer split skipped (--split-skip-if-fits): CUDA0 (%s) holds all "
                                     "%zu profiled pairs (%.2f GiB) with the session (%.2f GiB, %lld-token context), "
                                     "the drafter and the reserve: %.2f GiB free, %.2f GiB to spare - one GPU\n",
                             dp.name, prof.size(), (double) pairs_bytes / 1073741824.0, (double) session / 1073741824.0,
                             (long long) o.max_context, (double) fb / 1073741824.0,
                             (double) (room - pairs_bytes) / 1073741824.0);
                multi_gpu = false;
                split_auto = false;
                split_devs.clear();
                split_at.clear();
                o.layer_split.clear();
            } else {
                std::fprintf(stderr, "hero generate: --split-skip-if-fits: CUDA0 (%s) would hold only %.2f of the "
                                     "profile's %.2f GiB (%.2f GiB free, %.2f GiB for the session, drafter and "
                                     "reserve): the split stays\n", dp.name,
                             (double) std::max<int64_t>(room, 0) / 1073741824.0, (double) pairs_bytes / 1073741824.0,
                             (double) fb / 1073741824.0, (double) held_back / 1073741824.0);
            }
        }
    }
    hero::core::Verifier::set_commit_async(!multi_gpu);

    const bool mtp_first_ok = [&] {
        if (o.mtp.empty() || o.spec < 2) return false;
        if (const char* fh = std::getenv("HERO_MTP_FULL_HEAD"); fh != nullptr && fh[0] == '1') return false;
        std::error_code ec;
        return o.mtp_draft_vocab.empty() ? std::filesystem::exists(std::filesystem::path(o.mtp) / "draft_vocab.bin", ec)
                                         : std::filesystem::exists(o.mtp_draft_vocab, ec);
    }();
    const bool pw_auto = o.pipeline_windows < 0;
    if (pw_auto) {
        static const char* ae = std::getenv("HERO_PIPELINE_AUTO");
        static const char* am = std::getenv("HERO_PIPELINE_AUTO_MIN_STAGES");

        const size_t min_st = am != nullptr ? (size_t) std::max(2, std::atoi(am))
                                            : (mtp_first_ok && mtp_first_default_on() ? 2 : 3);
        bool on = o.serve && multi_gpu && !split_same && split_devs.size() + 1 >= min_st && !(ae != nullptr && std::atoi(ae) == 0);
#if defined(HERO_USE_HIP)
        on = on && decode_defaults_arch_ok();
#else
        on = false;
#endif
        const bool helpers_a = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        on = on && !o.mtp.empty() && o.spec >= 2 && o.batch == 0 && o.peer_device < 0 && !helpers_a && !o.adapt_async;
        o.pipeline_windows = on ? 2 : 0;
        if (on)
            std::fprintf(stderr, "hero generate: --pipeline-windows 2 is on by default for a layer split of %zu stages "
                                 "(--pipeline-windows 0 or HERO_PIPELINE_AUTO=0 turns it off)\n", split_devs.size() + 1);
    }
    if (o.pipeline_windows > 0) {
        const bool helpers = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        const char* off = !o.serve ? "it needs --serve"
                        : split_same ? "it needs each stage of the layer split on its own GPU"
                        : !multi_gpu ? "it needs a layer split on two GPUs"
                        : split_devs.empty() ? "it needs a layer split into two or more stages"
                        : split_devs.size() > 1 && o.pipeline_windows == 1 ? "--pipeline-windows 1 needs exactly two stages"
                        : split_devs.size() > 1 && o.adapt_async ? "not with --adapt-async on three or more stages"
                        : o.mtp.empty() || o.spec < 2 ? "it needs the MTP drafter (--mtp, --spec)"
                        : o.batch != 0 ? "not with --batch slots"
                        : o.peer_device >= 1 ? "not with --peer-device"
                        : helpers ? "not with the helper caches (--expert-cache-device1..3, --remote-expert-opt)"
                        : nullptr;
        if (off != nullptr) {
            std::fprintf(stderr, "hero generate: --pipeline-windows %d is off: %s\n", o.pipeline_windows, off);
            o.pipeline_windows = 0;
        } else if (!pw_auto && o.pipeline_windows >= 2 && split_devs.size() == 1) {

            const char* e0 = std::getenv("HERO_MTP_STAGE0");
            const bool first_card = mtp_first_ok && (e0 != nullptr ? std::atoi(e0) != 0 : mtp_first_default_on());
            if (!first_card)
                std::fprintf(stderr, "hero generate: note: --pipeline-windows %d on a layer split of two stages without the draft layer "
                                     "on the first card (%s): the draft chain then shares the last card with its window and the "
                                     "pipeline lost to the serial loop on 2x R9700 before 0.1.44 (docs/MULTI_GPU.md); kept as asked, "
                                     "--pipeline-windows 0 turns it off\n", o.pipeline_windows,
                             !mtp_first_ok ? "it needs --mtp with --spec 2 or more and the draft head's subset file (draft_vocab.bin)"
                                           : "HERO_MTP_STAGE0=1 asks for it");
        }
    }

    std::vector<std::unique_ptr<GpuStage>> stages;

    auto load_stage_weights = [&](GpuStage& st, int64_t lb, int64_t le, bool trim) -> bool {
        std::set<std::string> skip_s = skip_base;
        uint64_t pool_s = pool_bytes;
        if (trim) {
            add_foreign(lb, le, skip_s, false);
            hero::core::NativeDense::set_layer_range((int) lb, (int) le);
            if (!hero::core::WeightTable::pool_bytes(o.pack, pool_s, err, &skip_s)) {
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return false;
            }
            std::fprintf(stderr, "hero generate: layer split: CUDA%d loads the dense weights of layers %lld-%lld only\n",
                         st.dev, (long long) lb, (long long) le - 1);
        } else {
            skip_s = skip;
        }
        void* arena_s = nullptr;
        if (cudaMalloc(&arena_s, pool_s) != cudaSuccess ||
            !st.wt.load(o.pack, arena_s, pool_s, err, skip_s.empty() ? nullptr : &skip_s)) {
            cudaGetLastError();
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::fprintf(stderr, "hero generate: layer split, CUDA%d weights: %s (%llu MiB needed, %llu MiB of %llu "
                                 "MiB free on that card)\n", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str(),
                         (unsigned long long) (pool_s >> 20), (unsigned long long) (free_b >> 20),
                         (unsigned long long) (total_b >> 20));
            {
                std::vector<int> report_devs;
                int cur = 0;
                if (cudaGetDevice(&cur) == cudaSuccess) report_devs.push_back(cur); else (void) cudaGetLastError();
                for (const int d : split_devs) report_devs.push_back(d);
                print_startup_gpu_report(report_devs);
            }
            return false;
        }
        if (!o.native_dense_gguf.empty() && !st.dense.load(o.native_dense_gguf, st.wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d native dense projections: %s\n", st.dev,
                         err.c_str());
            return false;
        }
        return true;
    };
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        double free_gib = 0;
        if (!hero::core::RemoteExperts::preflight(st.dev, free_gib, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        const hero::core::OnDevice on(st.dev);

        if (!late_weights) {
            const int64_t lb = stage_trim ? split_at[i] : 0;
            const int64_t le = stage_trim ? (i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers) : 0;
            if (!load_stage_weights(st, lb, le, stage_trim)) return 1;
        }

        if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st.adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d: its streams failed\n", st.dev);
            return 1;
        }

        if (!hero::kernels::cvec_replicate(err)) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }

        if (o.vision) {
            if (cudaMalloc(&st.mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "hero generate: layer split, CUDA%d: the image position table failed\n", st.dev);
                return 1;
            }
            hero::kernels::mrope_table_set(st.mrope);
        }

        st.pcie_frac = o.pcie_frac;
        if (!pcie_given && native_pack) {
            std::string bursts;
            const double bw = probe_pcie_h2d_gbps(&bursts);
            if (bw > 0.0) st.pcie_frac = fulcrum::pcie_frac_for_gbps(bw, 0.55);
            st.link_gbps = bw;
            std::fprintf(stderr, "hero generate: layer split: CUDA%d PCIe probe %.1f GB/s (best of %s) -> pcie_frac "
                                 "%.2f\n", st.dev, bw, bursts.c_str(), st.pcie_frac);
        }
        if (!late_weights) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "hero generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows the split search)\n", st.dev, (double) fb / 1073741824.0);
        }
    }
    GpuStage* const last_st = stages.empty() ? nullptr : stages.back().get();

    const bool mtp_first = [&] {
        if (!mtp_first_ok || o.pipeline_windows < 2 || stages.empty() || o.batch != 0) return false;
        const char* e = std::getenv("HERO_MTP_STAGE0");
        if (e != nullptr) return std::atoi(e) != 0;
        return mtp_first_default_on();
    }();

    std::vector<std::pair<int32_t, int32_t>> profile;
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!hero::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }

        if (o.expert_cache == 0) o.expert_cache = -1;

        if (o.peer_device >= 1) {
            const char* ph = std::getenv("HERO_PEER_HOT");
            const double f = ph ? std::atof(ph) : 0.45;
            const char* pa = std::getenv("HERO_PEER_HOT_AT");
            const size_t at = std::min(profile.size(), (size_t) (pa ? std::atoll(pa) : 8700));
            if (f > 0.0 && f < 1.0 && at > 0) {
                std::vector<std::pair<int32_t, int32_t>> keep, moved;
                for (size_t r = 0; r < at; ++r) {
                    const bool to_peer = (int64_t) ((double) (r + 1) * f) > (int64_t) ((double) r * f);
                    (to_peer ? moved : keep).push_back(profile[r]);
                }
                const size_t n_moved = moved.size();

                std::vector<std::pair<int32_t, int32_t>> out;
                out.reserve(profile.size());
                out.insert(out.end(), keep.begin(), keep.end());
                const size_t fill = std::min(profile.size(), at + n_moved);
                out.insert(out.end(), profile.begin() + (long) at, profile.begin() + (long) fill);
                out.insert(out.end(), moved.begin(), moved.end());
                out.insert(out.end(), profile.begin() + (long) fill, profile.end());
                profile.swap(out);
                std::fprintf(stderr, "hero generate: HERO_PEER_HOT %.2f: %zu of the first %zu ranked pairs moved "
                                     "behind rank %zu (the peer's)\n", f, n_moved, at, fill);
            }
        }
        std::fprintf(stderr, "hero generate: profile %s: %zu ranked pairs, built for %lld slots\n",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }

    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    if (!o.expert_profile_save.empty()) profile_loaded = profile;

    const bool pf_borrow = !o.no_prefill_borrow && !o.expert_profile.empty();

    const int64_t split_ring_mib =
        (multi_gpu && !pf_borrow && o.prefill_chunk >= hero::prefill::Prefill::stream_all_min_tokens())
            ? (int64_t) ((96ull * (uint64_t) hero::kernels::cpu::expert_layout().max_blob + (1ull << 20) - 1) >> 20)
            : 0;
    if (split_ring_mib > 0) hero::prefill::Prefill::set_ring_override(96);
    if (o.prefill_pipe >= 0.0) hero::prefill::Prefill::set_pipe(o.prefill_pipe);
    const int64_t split_pf_mib =
        (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 + split_ring_mib : 0;

    const int64_t kPipeWindowMib = o.pipeline_windows > 0 ? 160 : 0;
    const int64_t kPipeSnapMib = o.pipeline_windows >= 2 ? 96 : 0;
    auto gdn_snapshot_bytes = [&](const hero::core::SessionState& s0) -> size_t {
        return (size_t) s0.gdn_alloc * ((size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                        (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
    };

    bool carve_ok = true;
    std::map<std::pair<int64_t, int64_t>, uint64_t> carve_memo;
    auto carve_bytes = [&](int64_t lb, int64_t le) -> uint64_t {
        if (!late_weights) return 0;
        const std::pair<int64_t, int64_t> key(lb, le);
        if (const auto it = carve_memo.find(key); it != carve_memo.end()) return it->second;
        std::set<std::string> sk = skip_base;
        add_foreign(lb, le, sk, false);
        uint64_t total = 0;
        if (!hero::core::WeightTable::pool_bytes(o.pack, total, err, sk.empty() ? nullptr : &sk)) {
            carve_ok = false;
            return 0;
        }
        if (!o.native_dense_gguf.empty()) {
            uint64_t dense = 0;
            if (!hero::core::NativeDense::weight_bytes_for(o.native_dense_gguf, wt, o.native_ple_key, lb, le, dense, err)) {
                carve_ok = false;
                return 0;
            }
            total += dense;
        }
        carve_memo.emplace(key, total);
        return total;
    };
    static const bool place_with_reserve = [] {
        const char* v = std::getenv("HERO_SPLIT_OWN_PLACE");
        return v != nullptr && std::string(v) == "reserve";
    }();
    auto stage_room = [&](int dev, bool later, bool drafter, bool search = false) -> int64_t {
        const hero::core::OnDevice on(dev);
        size_t fb = 0, tb = 0;
        if (const cudaError_t e = cudaMemGetInfo(&fb, &tb); e != cudaSuccess)
            std::fprintf(stderr, "hero generate: layer split: CUDA%d free memory: %s\n", dev < 0 ? 0 : dev,
                         cudaGetErrorString(e));
        const int64_t pf = search && split_own_auto && !place_with_reserve ? 0 : split_pf_mib;
        const int64_t base_reserve =
            later && o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
        hero::program::stage_reserve::Inputs rin;
        rin.base_reserve_mib = base_reserve;
        rin.prompt_buffers_mib = pf;
        rin.later = later;
        rin.drafter = drafter;
        rin.pipe_window_mib = kPipeWindowMib;
        rin.pipe_snap_mib = kPipeSnapMib;
        return hero::program::stage_reserve::room_bytes((int64_t) fb, rin);
    };
    if (multi_gpu && split_auto) {
        const auto& lay = hero::kernels::cpu::expert_layout();
        const int ns = (int) stages.size() + 1;
        std::vector<int64_t> cap((size_t) ns), used((size_t) ns);

        auto stage_left = [&](int i, int64_t lb, int64_t le) -> int64_t {
            return cap[(size_t) i] - (int64_t) hero::core::session_bytes(g, o.max_context, K, lb, le) -
                   (i == 0 ? 0 : (int64_t) carve_bytes(lb, le));
        };
        std::vector<double> layer_ms((size_t) ns);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            cap[(size_t) i] = stage_room(i == 0 ? -1 : dev, i > 0, mtp_first ? i == 0 : i + 1 == ns, true);
            int sms = 0, khz = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess || khz <= 0) khz = 1800000;
            cudaGetLastError();
            double speed = std::max(1.0, (double) sms * (double) khz / 1e6);

            if (const char* sc = std::getenv("HERO_SPLIT_SPEED_SCALE"); sc != nullptr && *sc) {
                const char* p = sc;
                for (int k = 0; k < i && p != nullptr; ++k) { p = std::strchr(p, ','); if (p) ++p; }
                const double f = p != nullptr ? std::atof(p) : 0.0;
                if (f > 0.0) speed = std::max(1.0, speed * f);
            }
            layer_ms[(size_t) i] = 0.33 * (84.0 * 2.617) / speed;
            std::fprintf(stderr, "hero generate: layer split auto: CUDA%d %d SMs at %.2f GHz -> %.2f ms per layer, "
                                 "%.2f GiB free before its session carve\n", dev, sms, khz / 1e6, layer_ms[(size_t) i],
                         (double) cap[(size_t) i] / 1073741824.0);
        }

        std::vector<double> link_gbps((size_t) ns, -1.0);
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const hero::core::OnDevice on(dev);
            std::string bursts;
            link_gbps[(size_t) i] = native_pack ? probe_pcie_h2d_gbps(&bursts) : -1.0;
        }

        static const bool link_abs = [] { const char* v = std::getenv("HERO_SPLIT_LINK_ABS"); return v && v[0] == '1'; }();
        static const bool split_uniform = [] { const char* v = std::getenv("HERO_SPLIT_UNIFORM"); return v && v[0] == '1'; }();
        std::vector<double> link_scale = hero::program::split_rules::link_miss_scale(link_gbps);
        for (int i = 0; i < ns; ++i) {
            const double bw = link_gbps[(size_t) i];
            if (split_uniform) link_scale[(size_t) i] = 1.0;
            else if (link_abs) link_scale[(size_t) i] = bw > 0.0 ? std::clamp(20.0 / bw, 1.0, 64.0) : 1.0;
            std::fprintf(stderr, "hero generate: layer split auto: CUDA%d link %.1f GB/s -> miss cost x%.2f\n",
                         i == 0 ? 0 : stages[(size_t) i - 1]->dev, bw, link_scale[(size_t) i]);
        }
        const double miss_ms = std::getenv("HERO_SPLIT_MISS_MS") ? std::atof(std::getenv("HERO_SPLIT_MISS_MS")) : 190.0;

        const size_t n_ranked = profile.size();
        const double cover_b = std::getenv("HERO_SPLIT_COVER_B") ? std::atof(std::getenv("HERO_SPLIT_COVER_B")) : 3.0;
        std::vector<double> mass(n_ranked);
        double total_mass = 0;

        const bool coverage_curve = ns >= 4 || std::getenv("HERO_SPLIT_COVER_B") != nullptr;
        for (size_t r = 0; r < n_ranked; ++r) {
            if (!coverage_curve) {
                total_mass += (mass[r] = std::pow((double) r + 1.0, -1.2));
                continue;
            }
            const double hi = std::pow(1.0 - (double) r / (double) n_ranked, cover_b);
            const double lo = std::pow(1.0 - (double) (r + 1) / (double) n_ranked, cover_b);
            total_mass += (mass[r] = hi - lo);
        }
        auto cost = [&](int64_t l) -> int64_t {
            return native_pack ? hero::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), slot_guard)
                               : (int64_t) lay.max_blob;
        };

        std::vector<int64_t> held_cnt((size_t) ns, 0);
        const int64_t kAutoLendPct = [] {
            const char* v = std::getenv("HERO_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v)
                     : (int64_t) (hero::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
        }();
        auto predict = [&](const std::vector<int64_t>& at, double& held_mass, int64_t& held) -> double {

            std::vector<int64_t> capr((size_t) ns);
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1];
                const int64_t le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                capr[(size_t) i] = stage_left(i, lb, le);
            }
            std::fill(used.begin(), used.end(), 0);
            std::fill(held_cnt.begin(), held_cnt.end(), 0);
            held_mass = 0;
            held = 0;
            std::vector<double> mass_i((size_t) ns, 0.0), held_i((size_t) ns, 0.0);
            std::vector<bool> full((size_t) ns, false);
            for (size_t r = 0; r < profile.size(); ++r) {
                const int64_t l = profile[r].first;
                int st = 0;
                while (st + 1 < ns && l >= at[(size_t) st]) ++st;
                mass_i[(size_t) st] += mass[r];
                if (full[(size_t) st]) continue;
                if (used[(size_t) st] + cost(l) > capr[(size_t) st]) { full[(size_t) st] = true; continue; }
                used[(size_t) st] += cost(l);
                held_mass += mass[r];
                held_i[(size_t) st] += mass[r];
                ++held;
                ++held_cnt[(size_t) st];
            }
            held_mass /= std::max(total_mass, 1e-9);

            double ms = 0.0;
            for (int i = 0; i < ns; ++i)
                ms += miss_ms * link_scale[(size_t) i] * std::max(0.0, mass_i[(size_t) i] - held_i[(size_t) i]) /
                      std::max(total_mass, 1e-9);
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1], le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                ms += (double) (le - lb) * layer_ms[(size_t) i];
            }
            return ms;
        };
        std::vector<int64_t> best, at((size_t) ns - 1);
        double best_ms = 1e30, best_mass = 0;
        int64_t best_held = 0, tried = 0;

        double best_max = 1e30;
        auto stage_max = [&](const std::vector<int64_t>& cuts) {
            double m = 0;
            for (int i = 0; i < ns; ++i) {
                const int64_t lb = i == 0 ? 0 : cuts[(size_t) i - 1], le = i + 1 < ns ? cuts[(size_t) i] : g.n_layers;
                m = std::max(m, (double) (le - lb) * layer_ms[(size_t) i]);
            }
            return m;
        };
        const double tie_eps = 1e-6;

        auto chunk_bytes = [&](int64_t lb, int64_t c) -> uint64_t {
            hero::core::qsa_set_kv_resident(o.kv_resident);
            const hero::kernels::QsaShapes s = hero::core::qsa_shapes(g);
            const int64_t pages = (o.max_context + s.page_size - 1) / s.page_size;
            int mode = 0;
            const int64_t kv_res = hero::core::qsa_kv_resident();
            if (kv_res > 0) {
                const int64_t r = (std::max(kv_res, hero::core::qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
                if (r < pages) mode = 1;
            }
            const bool q4 = hero::core::qsa_kv_q4();
            const bool hyb = hero::core::qsa_kv_hybrid();
            const bool i8 = hero::core::qsa_kv_int8() && !q4;
            std::vector<hero::core::QsaState> qs((size_t) g.n_qsa_layers());
            for (int64_t j = 0; j < g.n_qsa_layers(); ++j) {
                qs[(size_t) j].max_cells = o.max_context;
                qs[(size_t) j].kv_mode = mode;
                qs[(size_t) j].n_pages = pages;
                qs[(size_t) j].kv_int8 = i8;
                qs[(size_t) j].kv_q4 = q4;
                qs[(size_t) j].kv_hybrid = hyb;
            }
            hero::core::SessionState ss{};
            ss.max_cells = o.max_context;
            ss.qsa_states = qs.data();
            const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
            ss.qsa_ord0 = (int) (lb / I);

            return hero::prefill::Prefill::bytes_needed_no_ring(g, ss, c);
        };
        struct PartStat { int64_t lb, le; int64_t used; int64_t cnt; int64_t cap; };
        auto can_start = [&](const std::vector<PartStat>& parts) -> bool {
            const int64_t kMaxBlob = (int64_t) nibble_max_slot_bytes();
            auto slots_est_of = [&](int i, uint64_t cn) -> int64_t {
                if (parts[i].cnt <= 0) return -1;
                const uint64_t avg = (parts[i].used > 0)
                    ? (uint64_t) parts[i].used / (uint64_t) parts[i].cnt : (uint64_t) kMaxBlob;
                return (int64_t) ((cn + avg - 1) / avg);
            };
            auto fit_one = [&](int i, int64_t c, bool cap) -> bool {
                const int64_t k = slots_est_of(i, chunk_bytes(parts[i].lb, c));
                if (k <= 0 || k + 128 > parts[i].cnt) return false;
                return !(cap && k * 100 > kAutoLendPct * parts[i].cnt);
            };
            auto all_fit = [&](int64_t c, bool cap) -> bool {
                for (int i = 0; i < ns; ++i) if (!fit_one(i, c, cap)) return false;
                return true;
            };

            int64_t chunk = 0;
            if (o.prefill_auto) {
                int64_t lo = 1, hi = 8192 / 256, best = 0;
                while (lo <= hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (all_fit(mid * 256, true)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
                }
                chunk = best;
            } else {
                for (int64_t c = o.prefill_chunk; c >= 256; c /= 2) if (all_fit(c, false)) { chunk = c; break; }
            }
            auto room_mib = [&](int i) -> int64_t { return (int64_t) ((parts[i].cap - parts[i].used) >> 20); };
            static const bool gate_dbg = std::getenv("HERO_LAYER_SPLIT_GATE") != nullptr;
            if (gate_dbg) {
                std::fprintf(stderr, "gate: K=%lld chunk=%lld", (long long) (ns == 2 ? parts[1].lb : 0), (long long) chunk);
                for (int i = 0; i < ns; ++i) {
                    const uint64_t cn = chunk_bytes(parts[i].lb, chunk > 0 ? chunk : 256);
                    std::fprintf(stderr, " | CUDA%d lb=%lld cnt=%lld used=%lldMiB cap=%lldMiB room=%lldMiB need=%lldMiB slots=%lld",
                                 i == 0 ? 0 : (int) stages[(size_t) i - 1]->dev, (long long) parts[i].lb,
                                 (long long) parts[i].cnt, (long long) (parts[i].used >> 20),
                                 (long long) (parts[i].cap >> 20), (long long) room_mib(i),
                                 (long long) (cn >> 20), (long long) slots_est_of(i, cn));
                }
                std::fprintf(stderr, "\n");
            }
            if (chunk == 0) {
                for (int i = 0; i < ns; ++i)
                    if (room_mib(i) < (int64_t) (chunk_bytes(parts[i].lb, 256) >> 20) + 1536) return false;
                return true;
            }
            for (int i = 0; i < ns; ++i) {
                const uint64_t cn = chunk_bytes(parts[i].lb, chunk);
                const int64_t k = slots_est_of(i, cn);
                const bool lends = k > 0 && k + 128 <= parts[i].cnt && k * 100 <= kAutoLendPct * parts[i].cnt;
                if (lends) continue;
                if (room_mib(i) >= (int64_t) (cn >> 20) + 1536) continue;
                return false;
            }
            return true;
        };

        auto parts_of = [&](const std::vector<int64_t>& at) {
            std::vector<PartStat> parts((size_t) ns);
            for (int i = 0; i < ns; ++i) {
                parts[i].lb = i == 0 ? 0 : at[i - 1];
                parts[i].le = i + 1 < ns ? at[i] : g.n_layers;
                parts[i].used = used[i];
                parts[i].cnt = held_cnt[i];
                parts[i].cap = stage_left(i, parts[i].lb, parts[i].le);
            }
            return parts;
        };
        bool gate_on = true;
        int64_t min_stage_layers = 1;
        std::vector<int64_t> stage_floors;

        std::vector<std::pair<double, std::vector<int64_t>>> priced;
        auto consider = [&]() {
            if (min_stage_layers > 1 && hero::program::split_rules::smallest_stage(at, g.n_layers) < min_stage_layers)
                return;
            if (!stage_floors.empty() && hero::program::split_rules::below_floors(at, g.n_layers, stage_floors))
                return;
            double hm = 0;
            int64_t held = 0;
            const double ms = predict(at, hm, held);
            ++tried;
            if (ns <= 3) priced.emplace_back(ms, at);
            const double mx = stage_max(at);
            if (ms < best_ms - tie_eps || (ms <= best_ms + tie_eps && mx < best_max - tie_eps)) {

                if (gate_on && !can_start(parts_of(at))) return;
                best = at; best_ms = std::min(ms, best_ms); best_mass = hm; best_held = held; best_max = mx;
            }
        };
        const int64_t L = g.n_layers;

        auto proportional = [&]() {
            double total = 0;
            for (const double c : layer_ms) total += 1.0 / c;
            double acc = 0;
            for (int i = 0; i + 1 < ns; ++i) {
                acc += 1.0 / layer_ms[(size_t) i];
                at[(size_t) i] = std::clamp<int64_t>((int64_t) std::llround(acc / total * (double) L),
                                                     i == 0 ? 2 : at[(size_t) i - 1] + 1, L - (ns - 1 - i));
            }
            consider();
        };
        auto search = [&]() {
        priced.clear();
        if (ns == 2) {
            for (int64_t k = 2; k < L; ++k) { at[0] = k; consider(); }

            if (best.empty()) proportional();
        } else if (ns == 3) {
            for (int64_t k1 = 2; k1 + 1 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 < L; ++k2) { at[0] = k1; at[1] = k2; consider(); }
            if (best.empty()) proportional();
        } else if (ns == 4) {

            const size_t stride = (size_t) L + 1;
            std::vector<double> held_mass_at((size_t) ns * (size_t) L * stride, -1.0);
            std::vector<int64_t> held_at(held_mass_at.size(), 0);
            std::vector<int64_t> used_at(held_mass_at.size(), 0);
            auto range_hold = [&](int i, int64_t lb, int64_t le) -> size_t {
                const size_t key = ((size_t) i * (size_t) L + (size_t) lb) * stride + (size_t) le;
                if (held_mass_at[key] < 0.0) {

                    const int64_t room = stage_left(i, lb, le);
                    double hm = 0;
                    int64_t used = 0, cnt = 0;
                    for (size_t r = 0; r < profile.size(); ++r) {
                        const int64_t l = profile[r].first;
                        if (l < lb || l >= le) continue;
                        if (used + cost(l) > room) break;
                        used += cost(l);
                        hm += mass[r];
                        ++cnt;
                    }
                    held_mass_at[key] = hm;
                    held_at[key] = cnt;
                    used_at[key] = used;
                }
                return key;
            };
            const double denom = std::max(total_mass, 1e-9);
            for (int64_t k1 = 2; k1 + 2 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 + 1 < L; ++k2)
                    for (int64_t k3 = k2 + 1; k3 < L; ++k3) {
                        const size_t a = range_hold(0, 0, k1), b = range_hold(1, k1, k2);
                        const size_t c = range_hold(2, k2, k3), d = range_hold(3, k3, L);
                        const double hm = held_mass_at[a] + held_mass_at[b] + held_mass_at[c] + held_mass_at[d];
                        const double ms = miss_ms * (1.0 - hm / denom) +
                                          (double) k1 * layer_ms[0] + (double) (k2 - k1) * layer_ms[1] +
                                          (double) (k3 - k2) * layer_ms[2] + (double) (L - k3) * layer_ms[3];
                        if (min_stage_layers > 1 &&
                            hero::program::split_rules::smallest_stage({k1, k2, k3}, L) < min_stage_layers) continue;
                        if (!stage_floors.empty() && hero::program::split_rules::below_floors({k1, k2, k3}, L, stage_floors)) continue;
                        ++tried;
                        const double mx = stage_max({k1, k2, k3});
                        if (!(ms < best_ms - tie_eps || (ms <= best_ms + tie_eps && mx < best_max - tie_eps))) continue;
                        if (gate_on) {
                            const int64_t lbs[4] = {0, k1, k2, k3};
                            const int64_t les[4] = {k1, k2, k3, L};
                            std::vector<PartStat> parts((size_t) ns);
                            for (int i = 0; i < ns; ++i) {
                                const size_t key = i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
                                parts[i].lb = lbs[i];
                                parts[i].le = les[i];
                                parts[i].used = used_at[key];
                                parts[i].cnt = held_at[key];
                                parts[i].cap = stage_left(i, lbs[i], les[i]);
                            }
                            if (!can_start(parts)) continue;
                        }
                        best = {k1, k2, k3};
                        best_ms = std::min(ms, best_ms);
                        best_max = mx;
                        best_mass = hm / denom;
                        best_held = held_at[a] + held_at[b] + held_at[c] + held_at[d];
                    }

            if (best.empty()) proportional();
        } else {

            proportional();
        }
        };
        search();

        if (!best.empty() && hero::program::split_rules::restriction_possible(g.n_layers, ns) &&
            hero::program::split_rules::has_tiny_stage(best, g.n_layers)) {
            const std::vector<int64_t> first = best;
            const double first_ms = best_ms;
            auto fmt = [](const std::vector<int64_t>& v) {
                std::string s;
                for (const int64_t k : v) s += (s.empty() ? "" : ",") + std::to_string(k);
                return s;
            };

            bool share_pick = false;
            if (ns == 2) {
                std::vector<int64_t> rooms((size_t) ns);
                for (int i = 0; i < ns; ++i)
                    rooms[(size_t) i] = stage_left(i, g.n_layers * i / ns, g.n_layers * (i + 1) / ns);
                const std::vector<int64_t> floors = hero::program::split_rules::share_floors(rooms, g.n_layers);
                if (hero::program::split_rules::floors_exceed_minimum(floors)) {
                    best.clear();
                    best_ms = 1e30; best_max = 1e30; best_mass = 0; best_held = 0;
                    stage_floors = floors;
                    search();
                    stage_floors.clear();
                    share_pick = !best.empty();
                    if (share_pick)
                        std::fprintf(stderr, "hero generate: layer split auto: K=%s would give a stage fewer than %lld layers "
                                             "(a tiny expert cache there clamps the prompt chunk of every card, #1616) and "
                                             "leave that card idle; chose K=%s instead, which gives each card at least its "
                                             "share of the layers by its room for experts (%.1f ms per decode window, not %.1f; "
                                             "--layer-split N sets it by hand, #2644)\n", fmt(first).c_str(),
                                     (long long) hero::program::split_rules::kMinStageLayers, fmt(best).c_str(), best_ms,
                                     first_ms);
                }
            }
            if (!share_pick) {
                best.clear();
                best_ms = 1e30; best_max = 1e30; best_mass = 0; best_held = 0;
                min_stage_layers = hero::program::split_rules::kMinStageLayers;
                search();
                min_stage_layers = 1;
                if (best.empty()) {
                    best = first; best_ms = first_ms;
                    std::fprintf(stderr, "hero generate: layer split auto: K=%s gives a stage fewer than %lld layers (a "
                                         "tiny expert cache clamps the prompt chunk, #1616), but no placement with at least "
                                         "that many layers can start; keeping it\n", fmt(first).c_str(),
                                 (long long) hero::program::split_rules::kMinStageLayers);
                } else {
                    std::fprintf(stderr, "hero generate: layer split auto: K=%s would give a stage fewer than %lld layers "
                                         "(a tiny expert cache there clamps the prompt chunk of every card, #1616); chose "
                                         "K=%s instead (%.1f ms per decode window, not %.1f)\n", fmt(first).c_str(),
                                 (long long) hero::program::split_rules::kMinStageLayers, fmt(best).c_str(), best_ms,
                                 first_ms);
                }
            }
        }

        auto split_diagnosis = [&](const std::vector<int64_t>& at) {
            const int64_t c = 512;
            for (int i = 0; i < ns; ++i) {
                const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
                const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1];
                const int64_t le = i + 1 < ns ? at[(size_t) i] : g.n_layers;
                const uint64_t cn = chunk_bytes(lb, c);
                const int64_t room_mib = (int64_t) (stage_left(i, lb, le) >> 20);
                std::fprintf(stderr, "hero generate:   CUDA%d: a 512-token prompt needs %lld MiB of its own buffers "
                                     "(+512 MiB headroom); %lld MiB is left for them after its session and cache\n",
                             dev, (long long) (cn >> 20), (long long) room_mib);
            }
            std::fprintf(stderr, "hero generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        };
        if (best.empty()) {

            std::fprintf(stderr, "hero generate: layer split auto: no placement can start the prompt path on the "
                                 "figures here; choosing by decode speed alone\n");
            gate_on = false;
            search();
            if (!best.empty()) split_diagnosis(best);
        }
        if (best.empty()) {
            std::fprintf(stderr, "hero generate: --layer-split auto: no valid split for %d GPUs (this model has %lld layers)\n",
                         ns, (long long) g.n_layers);
            return 2;
        }
        if (!carve_ok) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        split_at = best;
        std::string ks;
        for (const int64_t k : split_at) ks += (ks.empty() ? "" : ",") + std::to_string(k);
        std::fprintf(stderr, "hero generate: layer split auto: K=%s - predicted %.1f ms per decode window; the caches "
                             "hold %lld of %zu profiled pairs (~%.1f%% of the routed mass), best of %lld placements\n",
                     ks.c_str(), best_ms, (long long) best_held, profile.size(), 100.0 * best_mass, (long long) tried);

        {
            const double lo = *std::min_element(layer_ms.begin(), layer_ms.end());
            const double hi = *std::max_element(layer_ms.begin(), layer_ms.end());
            const double llo = *std::min_element(link_scale.begin(), link_scale.end());
            const double lhi = *std::max_element(link_scale.begin(), link_scale.end());
            const bool mixed = hi > lo * 1.10 || lhi > llo * 1.10;
            const double near_pct = std::getenv("HERO_SPLIT_NEAR_TIE_PCT") ? std::atof(std::getenv("HERO_SPLIT_NEAR_TIE_PCT")) : 4.0;
            if (mixed && near_pct > 0 && ns <= 3 && best_ms > 0 && !priced.empty()) {
                const std::vector<int64_t>* alt = nullptr;
                double alt_ms = 1e30;
                for (const auto& pc : priced) {
                    if (pc.first > best_ms * (1.0 + near_pct / 100.0) || pc.first >= alt_ms) continue;
                    int64_t dist = 0;
                    for (size_t i = 0; i < pc.second.size() && i < best.size(); ++i)
                        dist = std::max<int64_t>(dist, std::llabs(pc.second[i] - best[i]));
                    if (dist < 3) continue;
                    if (gate_on && !can_start(parts_of(pc.second))) continue;
                    alt = &pc.second;
                    alt_ms = pc.first;
                }
                if (alt != nullptr) {
                    std::string as;
                    for (const int64_t k : *alt) as += (as.empty() ? "" : ",") + std::to_string(k);
                    std::fprintf(stderr, "hero generate: layer split auto: NEAR TIE - K=%s is predicted %.1f ms per decode "
                                         "window, within %.1f%% of K=%s (%.1f ms); the cards differ, so the prediction may not "
                                         "rank them (it prices decode, not the prompt). To try the other: --layer-split %s\n",
                                 as.c_str(), alt_ms, 100.0 * (alt_ms / best_ms - 1.0), ks.c_str(), best_ms, as.c_str());
                }
            }
        }
    }
    for (size_t i = 0; i < split_at.size(); ++i)
        if (split_at[i] >= g.n_layers) {
            std::fprintf(stderr, "hero generate: --layer-split: layer %lld is past the last (%lld)\n",
                         (long long) split_at[i], (long long) (g.n_layers - 1));
            return 2;
        }

    auto stage_of = [&](int64_t l) -> int {
        int st = 0;
        while (st < (int) split_at.size() && l >= split_at[(size_t) st]) ++st;
        return st;
    };

    std::vector<std::pair<int32_t, int32_t>> profile_all;
    if (multi_gpu) {
        profile_all = profile;
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }

    if (late_weights)
        for (size_t i = 0; i < stages.size(); ++i) {
            GpuStage& st = *stages[i];
            const hero::core::OnDevice on(st.dev);
            size_t before = 0, total_b = 0;
            cudaMemGetInfo(&before, &total_b);
            if (!load_stage_weights(st, st.lb, st.le, true)) return 1;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            {

                const uint64_t took = before > fb ? (uint64_t) (before - fb) : 0;
                const uint64_t priced = carve_bytes(st.lb, st.le);
                if (priced < took || priced - took > took / 20)
                    std::fprintf(stderr, "hero generate: layer split, CUDA%d: WARNING the split search priced this "
                                         "stage's weights at %llu MiB, it took %llu MiB\n", st.dev,
                                 (unsigned long long) (priced >> 20), (unsigned long long) (took >> 20));
            }
            std::fprintf(stderr, "hero generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows)\n", st.dev, (double) fb / 1073741824.0);
        }

    {
        const hero::core::OnDevice on0(primary_device);
        const int64_t hi0 = multi_gpu ? split_at[0] : -1;

        {
            const char* ev = std::getenv("HERO_KV_GROW");
            bool remote = false;
            for (const int r : o.expert_cache_remote) remote = remote || r > 0;
            const bool asked = ev != nullptr && ev[0] != '\0' ? ev[0] != '0' : o.kv_grow;
            const bool on = asked && !multi_gpu && o.kv_resident <= 0 &&
                            !o.expert_profile.empty() && !o.resident_cpu_experts && o.expert_cache != 0 && !remote &&
                            hero::core::vmm_available() &&

                            o.batch == 0 && !o.vram_elastic && o.peer_device < 0;
            if (asked && !on)
                std::fprintf(stderr, "hero generate: --kv-grow is off (one GPU, a profile, the whole K/V in VRAM, "
                                     "every expert in RAM, no --batch, --vram-elastic or --peer-device)\n");
            const char* iv = std::getenv("HERO_KV_GROW_INIT");
            hero::core::qsa_set_kv_elastic(on, iv != nullptr && std::atoll(iv) > 0 ? std::atoll(iv) : 16384);
            hero::core::ExpertCache::set_vmm(on);
        }
        if (cudaMalloc(&sbuf, hero::core::session_bytes(g, o.max_context, K, 0, hi0)) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: session state allocation failed\n");
            return 1;
        }
        if (hero::core::session_init(g, o.max_context, K, sbuf, ss, 0, hi0) == 0) {
            std::fprintf(stderr, "hero generate: session_init failed\n");
            return 1;
        }
        if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1)
            std::fprintf(stderr, "hero generate: KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                                 "%.2f GiB of pinned RAM\n",
                         (long long) (ss.qsa_states[ss.qsa_primary()].n_slots * 4),
                         (long long) o.max_context, (double) hero::core::qsa_kv_host_bytes() / 1073741824.0);

        ss.ple.hist = ss.ple_hist;

        hero::core::session_zero(ss, g, nullptr, main_cs);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero generate: zeroing the session state failed\n");
            return 1;
        }
        if (!o.ple_gguf.empty()) {
            if (!ss.ple.ready()) {
                std::fprintf(stderr, "hero generate: the PLE run is not ready after construction\n");
                return 1;
            }
            std::fprintf(stderr, "hero generate: PLE on, table %llu rows of %s\n",
                         (unsigned long long) ple_table.rows(), o.ple_gguf.c_str());
        }
    }
    mem_mark("the session (KV, GDN state, PLE history)");
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        const hero::core::OnDevice on(st.dev);
        void* sbuf_s = nullptr;
        if (cudaMalloc(&sbuf_s, hero::core::session_bytes(g, o.max_context, K, st.lb, st.le)) != cudaSuccess ||
            hero::core::session_init(g, o.max_context, K, sbuf_s, st.ss, st.lb, st.le) == 0) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d: the session state failed\n", st.dev);
            return 1;
        }
        const bool last = i + 1 == stages.size();
        const hero::core::WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !o.native_head_gguf.empty() && !st.head.load(o.native_head_shards, g.n_embd, wo_s->ne1, err))) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d head: %s%s\n", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str(),
                         wo_s == nullptr ? "" : vram_free_note().c_str());
            return 1;
        }
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr, "hero generate: layer split: CUDA%d holds its weights, session [%lld, %lld)%s; "
                             "%.2f GiB free\n", st.dev, (long long) st.lb, (long long) st.le,
                     last ? " and the head" : "", (double) fb / 1073741824.0);
    }

    auto batch_groups_for = [&](bool mtp_on) {
        hero::program::batch_groups::Input bin;
        bin.set = o.batch_groups_set;
        bin.auto_given = o.batch_groups_auto;
        bin.given = o.batch_groups;
        bin.batch = o.batch;
        bin.later_stages = (int) stages.size();
        bin.batch_mtp = mtp_on;
        bin.adapt_async = o.adapt_async != 0;
        { const char* ms = std::getenv("HERO_BATCH_MTP_SERIAL"); bin.mtp_serial = ms != nullptr && ms[0] != '\0' && ms[0] != '0'; }
#if !defined(HERO_USE_HIP)

        bin.nv_serial_faster = hero::program::batch_groups::nv_serial_wanted(std::getenv("HERO_BATCH_GROUPS_NV_SERIAL"),
                                                                              hero::qwen_defaults_026());
#endif
        { const char* mp = std::getenv("HERO_PIPED_MTP"); bin.mtp_piped = mp != nullptr && mp[0] != '\0' && mp[0] != '0'; }
        return hero::program::batch_groups::resolve(bin);
    };
    const char* batch_mtp_env = std::getenv("HERO_BATCH_MTP");
    bool batch_mtp = o.batch_mtp || (batch_mtp_env != nullptr && batch_mtp_env[0] != '\0' && batch_mtp_env[0] != '0');
    if (batch_mtp) {

        const char* why = o.batch < 2 ? "it needs --batch 2 or more" : o.mtp.empty() ? "it needs --mtp"
                        : o.spec < 2 ? "it needs --spec T (T >= 2)" : split_same
                        ? "it needs each stage of a layer split on its own GPU"
                        : !o.serve ? "it needs --serve" : nullptr;

        if (why == nullptr && !stages.empty() && batch_groups_for(true).groups > 1 && !batch_groups_for(true).mtp_piped)
            why = batch_groups_for(true).mtp_dropped
                ? "a layer split with --batch pipelines the slots in groups by default and the pipelined groups run no slot "
                  "drafts (4 streams on 2 GPUs: 25-30% faster than the serial MTP windows); --batch-groups 1 or "
                  "HERO_BATCH_MTP_SERIAL=1 keeps --batch-mtp with serial windows (fewer streams, or when prompts arrive "
                  "rarely, it can be the faster choice)"
                : "it does not combine with --batch-groups (pipelined slot groups) yet";

        if (why == nullptr && !stages.empty() && remote_caches)
            why = "it is not run with helper expert caches on a layer split";
        if (why != nullptr) {
            std::fprintf(stderr, "hero generate: WARNING: --batch-mtp is off: %s\n", why);
            batch_mtp = false;
        }
    }

    bool piped_mtp = batch_mtp && !stages.empty() && batch_groups_for(true).mtp_piped;

    int pm_drafts = 0;
    if (piped_mtp) {
        pm_drafts = std::clamp(std::atoi(std::getenv("HERO_PIPED_MTP")), 1,
                               std::max(1, std::min(o.spec - 1, (int) hero::kernels::kVerifyMaxT - 1)));
    }

    auto batch_max_t = [&]() -> int {
        if (batch_mtp && !piped_mtp) return (int) hero::kernels::kVerifyMaxT;
        const int plain = std::max(o.spec, std::min(o.batch, (int) hero::kernels::kVerifyMaxT));
        const int group_rows = (piped_mtp && o.batch_groups > 1 && o.batch > 0)
            ? std::min<int>(hero::kernels::kVerifyMaxT, (o.batch / o.batch_groups) * (1 + pm_drafts)) : 0;
        return std::max(plain, group_rows);
    };

    auto slots_in_windows = [&](int n) {
        const int cap = hero::kernels::kVerifyMaxT;
        if (batch_mtp || n <= cap) return n;
        const int asked = o.batch;
        for (; n > cap; --n) {
            o.batch = n;
            const int gr = batch_groups_for(batch_mtp).groups;
            if (!stages.empty() && gr > 1 && n % gr == 0 && n / gr <= cap && n <= cap * ((int) stages.size() + 1))
                break;
        }
        o.batch = asked;
        return n;
    };
    std::vector<std::vector<std::unique_ptr<hero::core::SessionState>>> bslot_ss;
    if (o.batch != 0) {
        const int cap = hero::kernels::kVerifyMaxT;
        const char* off = !o.serve ? "it needs --serve" : o.batch < 2 ? "it needs 2 or more slots"
                        : split_same ? "it needs each stage of a layer split on its own GPU" : nullptr;
        if (off != nullptr) {
            std::fprintf(stderr, "hero generate: WARNING: --batch %d is off: %s\n", o.batch, off);
            o.batch = 0;
        } else if (o.batch > cap && !batch_mtp) {
            const int n = slots_in_windows(o.batch);
            if (n < o.batch) {
                std::fprintf(stderr, "hero generate: WARNING: --batch %d: a batch window holds at most %d rows, so %d "
                                     "slots\n", o.batch, cap, n);
                o.batch = n;
            }
        }
    }

    int groups_said = 0;
    auto resolve_groups_auto = [&] {
        const auto r = batch_groups_for(batch_mtp);
        if (!r.from_auto) return;
        o.batch_groups = r.groups;
        if (groups_said == r.groups) return;
        groups_said = r.groups;
        if (r.serial == hero::program::batch_groups::Serial::TwoCardsSerialFaster)
            std::fprintf(stderr, "hero generate: --batch-groups auto: 1 group of %d slot%s - %s; --batch-groups %d asks for the "
                                 "pipelined groups\n", o.batch, o.batch == 1 ? "" : "s",
                         hero::program::batch_groups::serial_what(r.serial), r.would_be);
        else if (r.serial != hero::program::batch_groups::Serial::None)
            std::fprintf(stderr, "hero generate: --batch-groups auto: 1 group of %d slot%s - %s does not run in pipelined "
                                 "groups; --batch-groups %d would pipeline them and turn it off\n", o.batch,
                         o.batch == 1 ? "" : "s", hero::program::batch_groups::serial_what(r.serial), r.would_be);
        else
            std::fprintf(stderr, "hero generate: --batch-groups auto: %d group%s of %d slot%s\n", r.groups,
                         r.groups == 1 ? "" : "s", o.batch / r.groups, o.batch / r.groups == 1 ? "" : "s");
    };
    if (o.batch > 0) resolve_groups_auto();
    if (o.batch > 0 && o.batch_groups > 1 && (stages.empty() || o.batch % o.batch_groups != 0)) {
        std::fprintf(stderr, "hero generate: WARNING: --batch-groups %d needs a layer split and to divide --batch %d; "
                             "one group\n", o.batch_groups, o.batch);
        o.batch_groups = 1;
    }
    if (o.batch > 0) {
        bslot_ss.resize(1 + stages.size());
        int fit = o.batch;
        uint64_t bytes0 = 0;
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const int dev = k == 0 ? 0 : stages[k - 1]->dev;
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le;
            const hero::core::OnDevice on_k(dev);
            const uint64_t bytes = hero::core::session_bytes(g, o.max_context, K, lo, hi);
            if (k == 0) bytes0 = bytes;
            for (int b = 0; b < fit; ++b) {
                auto u = std::make_unique<hero::core::SessionState>();
                void* buf = nullptr;
                if (cudaMalloc(&buf, bytes) != cudaSuccess || hero::core::session_init(g, o.max_context, K, buf, *u, lo, hi) == 0) {
                    cudaGetLastError();
                    if (buf != nullptr) cudaFree(buf);
                    size_t fb = 0, tb = 0;
                    cudaMemGetInfo(&fb, &tb);
                    std::fprintf(stderr, "hero generate: WARNING: --batch %d: slot %d's session does not fit on CUDA%d "
                                         "(%.2f GiB each, %.2f GiB free); %d slot%s\n", o.batch, b, dev,
                                 (double) bytes / 1073741824.0, (double) fb / 1073741824.0, b, b == 1 ? "" : "s");
                    fit = b;
                    break;
                }
                hero::core::session_zero(*u, g, nullptr, nullptr);
                bslot_ss[k].push_back(std::move(u));
            }
            cudaDeviceSynchronize();
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "hero generate: --batch: %d slot sessions on CUDA%d (%.2f GiB each); %.2f GiB free\n",
                         (int) bslot_ss[k].size(), dev, (double) bytes / 1073741824.0, (double) fb / 1073741824.0);
        }
        for (auto& v : bslot_ss) if ((int) v.size() > fit) v.resize((size_t) fit);
        if (fit < 2) {
            std::fprintf(stderr, "hero generate: WARNING: --batch is off: not two slot sessions fit (a smaller "
                                 "--max-context or KV streaming, --kv-resident, makes them smaller)\n");
            bslot_ss.clear();
            o.batch = 0;
        } else {
            const int n = slots_in_windows(fit);
            if (n < fit) {
                std::fprintf(stderr, "hero generate: WARNING: --batch: %d slot sessions fit, and a batch window holds "
                                     "at most %d rows, so %d slots\n", fit, (int) hero::kernels::kVerifyMaxT, n);
                for (auto& v : bslot_ss) v.resize((size_t) n);
                fit = n;
            }
            o.batch = fit;
            resolve_groups_auto();
            if (o.batch_groups > 1 && o.batch % o.batch_groups != 0) o.batch_groups = 1;

            std::fprintf(stderr, "hero generate: --batch %d: the slot sessions take %.2f GiB of VRAM on CUDA0 that the "
                                 "expert cache would otherwise hold\n", o.batch,
                         (double) bytes0 * o.batch / 1073741824.0);
        }
    }

    if (piped_mtp) {
        const char* why = nullptr;
        char buf[160];
        const char* sc = std::getenv("HERO_BATCH_SELF_COMMIT");
        if (o.batch < 2 || o.batch_groups <= 1) {
            std::snprintf(buf, sizeof buf, "it needs 2 or more pipelined groups and %d slot%s in %d group%s are left", o.batch,
                          o.batch == 1 ? "" : "s", o.batch_groups, o.batch_groups == 1 ? "" : "s");
            why = buf;
        } else if (sc != nullptr && sc[0] != '\0' && sc[0] != '0') {
            why = "it does not combine with HERO_BATCH_SELF_COMMIT (the window would keep its rows itself)";
        } else if ((o.batch / o.batch_groups) * (1 + pm_drafts) > (int) hero::kernels::kVerifyMaxT) {
            std::snprintf(buf, sizeof buf, "a group's window would hold %d rows (%d slots x %d), more than %d",
                          (o.batch / o.batch_groups) * (1 + pm_drafts), o.batch / o.batch_groups, 1 + pm_drafts,
                          (int) hero::kernels::kVerifyMaxT);
            why = buf;
        }
        if (why != nullptr) {
            std::fprintf(stderr, "hero generate: WARNING: HERO_PIPED_MTP is off: %s\n", why);
            piped_mtp = false;
        } else {
            std::fprintf(stderr, "hero generate: HERO_PIPED_MTP: %d pipelined group%s of %d slot%s draft up to %d MTP "
                                 "proposal%s per slot each window\n", o.batch_groups, o.batch_groups == 1 ? "" : "s",
                         o.batch / o.batch_groups, o.batch / o.batch_groups == 1 ? "" : "s", pm_drafts,
                         pm_drafts > 1 ? "s" : "");
        }
    }

    hero::core::MtpDrafter mtp;
#if defined(HERO_HAVE_DFLASH2)
    hero::core::Dflash2Drafter df2;
    bool use_df2 = false;
#endif

    static const hero::core::ModelGeometry draft_geometry{};
    std::vector<std::unique_ptr<hero::core::MtpDrafter>> slot_mtp;

    {
        const hero::prefill::KvaConfig& kc = hero::prefill::kva_config();
        hero::prefill::KvaEngine& ke = hero::prefill::kva_engine();
        if (kc.explicit_on && !hero::prefill::kKvaBackend)
            std::fprintf(stderr, "hero generate: HERO_KVA is set, but this build has no state-only late-layer path; "
                                 "every prompt is read exactly\n");
        if (kc.on) {
            if (multi_gpu) ke.blocked = "a layer split across GPUs";
            else if (o.batch > 0) ke.blocked = "batch slots (--batch)";
            else if (o.peer_device >= 0) ke.blocked = "a peer device (--peer-device)";
            if (!ke.blocked.empty()) {
                if (kc.explicit_on)
                    std::fprintf(stderr, "hero generate: KVA (the approximate late-layer prompt read) is off here: %s\n",
                                 ke.blocked.c_str());
            }
            mtp.enable_cell_floor(kc.wants_cell_floor(ke, !o.mtp.empty() && o.spec >= 2));
        }
    }
    if (!o.mtp.empty()) {
        if (o.spec < 2) {
            std::fprintf(stderr, "hero generate: --mtp is ignored without --spec T (T >= 2)\n");
            o.mtp.clear();
        }
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        mtp.set_hnorm_per_stream(o.mtp_hnorm_stream);
        mtp.set_q4(o.mtp_q4 == "all" || o.mtp_q4 == "proj", o.mtp_q4 == "all" || o.mtp_q4 == "head");
        if (!o.mtp_draft_vocab.empty()) mtp.set_draft_vocab(o.mtp_draft_vocab);

        const hero::core::OnDevice on_mtp(last_st && !mtp_first ? last_st->dev : -1);

        const int mtp_t = o.pipeline_windows >= 2 ? hero::kernels::kVerifyMaxT : o.spec;
        if (o.pipeline_windows >= 2) mtp.set_force_capture(true);
        if (!o.mtp.empty() && !mtp.load(o.mtp, draft_geometry, last_st && !mtp_first ? last_st->ss : ss, mtp_t, err, o.mtp_window)) { std::fprintf(stderr, "hero generate: %s%s\n", err.c_str(), vram_free_note().c_str()); return 1; }
        mtp.set_ple_session(&ss);
#if defined(HERO_HAVE_DFLASH2)
        if (o.draft == "dflash2") {
            const char* why = o.mtp.empty() ? "it needs --mtp (the fallback) and --spec 2 or more"
                              : !native_pack ? "it needs a native pack"
                              : multi_gpu || o.batch > 0 || o.serve ? "it is for one card and the CLI run (not --serve, --batch or a layer split) in this build"
                              : o.draft_model.empty() ? "it needs --draft-model PACK (tools/dflash2_pack.py)" : nullptr;
            if (why == nullptr) {
                if (df2.load(o.draft_model, 0, err)) {
                    use_df2 = true;

                    cudaDeviceProp dp{};
                    if (cudaGetDeviceProperties(&dp, 0) == cudaSuccess) {
#if defined(HERO_USE_HIP)
                        const bool uma = hero::kernels::gfx_arch_is_gfx1151(dp.gcnArchName);
#else
                        const bool uma = false;
#endif
#if defined(HERO_USE_HIP)
                        const int cc_major = 0;
#else
                        const int cc_major = dp.major;
#endif
                        const int cap = o.draft_cap > 0 ? o.draft_cap : hero::core::dflash2_auto_cap(uma, cc_major);
                        if (cap > 0 && o.spec > cap) {
                            std::fprintf(stderr, "hero generate: --draft dflash2: windows capped at %d tokens (%s; --draft-cap N changes it)\n", cap,
                                         o.draft_cap > 0 ? "as asked" : "the width measured best on this card");
                            o.spec = cap;
                        }
#if !defined(HERO_USE_HIP)
                        if (o.draft_cap == 0 && hero::core::dflash2_small_nvidia(true, dp.totalGlobalMem))
                            std::fprintf(stderr, "hero generate: --draft dflash2: on a 12 GB NVIDIA card the MTP drafter was faster in most measurements "
                                                 "(code prompts at a window of 6 gained 3%%); continuing as asked\n");
#endif
                    }
                } else {
                    std::fprintf(stderr, "hero generate: --draft dflash2: %s. DFlash2 needs about 1.2 GiB of VRAM (the pack 0.76 GiB, its buffers and K/V ring "
                                         "0.25 GiB, a draft head 0.2 GiB); start with --vram-reserve-mib 1900 to keep it (the expert cache then gives up about 2.5%% "
                                         "of its experts to the CPU), or a smaller --max-context. The MTP drafts instead.\n", err.c_str());
                }
            } else {
                std::fprintf(stderr, "hero generate: --draft dflash2 is off: %s; the MTP drafts instead\n", why);
            }
        }
#endif
        if (batch_mtp) {

            for (int b = 0; b < o.batch; ++b) {
                auto d = std::make_unique<hero::core::MtpDrafter>();

                if (piped_mtp) d->set_force_capture(true);
                if (!d->load(o.mtp, draft_geometry, *bslot_ss.back()[(size_t) b], o.spec, err, o.mtp_window, &mtp)) {
                    std::fprintf(stderr, "hero generate: batch MTP slot %d: %s%s\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }
                d->set_max_drafts(piped_mtp ? pm_drafts : 1);
                d->set_ple_session(bslot_ss[0][(size_t) b].get());
                slot_mtp.push_back(std::move(d));
            }
            if (!slot_mtp.empty()) {
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                std::fprintf(stderr, "hero generate: --batch-mtp: %d slot drafters on CUDA%d (%.0f MiB of private K/V "
                                     "state and buffers each, sharing the solo drafter's weights); %.2f GiB free there\n",
                             (int) slot_mtp.size(), mtp.device(), (double) slot_mtp.front()->vram_bytes() / 1048576.0,
                             (double) fb / 1073741824.0);
            }
        }
    }

    const hero::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { std::fprintf(stderr, "hero generate: output.weight is missing\n"); return 1; }
    const int64_t n_vocab = wo->ne1;
    hero::core::NativeHead native_head;
    if (!o.native_head_gguf.empty() && !multi_gpu) {
        const auto head_t0 = std::chrono::steady_clock::now();
        if (!native_head.load(o.native_head_shards, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "hero generate: %s%s\n", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: experimental native Q5_K head, %llu bytes, in %.1f s\n",
                     (unsigned long long) native_head.weight_bytes(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
    }
    std::vector<float> logits((size_t) n_vocab);
    mem_mark("the native head");
    float* d_logits = nullptr;
    if (cudaMalloc(&d_logits, (size_t) n_vocab * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "hero generate: the logits buffer failed%s\n", vram_free_note().c_str());
        return 1;
    }
    bool prefill_head_alias_bound = false;
    const void* prefill_head_alias_at = nullptr;
    if (o.prefill_head_alias) {
        const char* why = !o.serve ? "it needs --serve"
                        : multi_gpu || !stages.empty() ? "it supports one GPU only"
                        : o.batch > 0 ? "it does not support --batch"
                        : o.pipeline_windows > 0 ? "it does not support --pipeline-windows"
                        : o.short_read > 0 ? "it needs --short-read 0"
                        : o.expert_cache != 1 && o.expert_cache >= 0 ? "it needs --expert-cache 1 or auto"
                        : o.mtp.empty() ? "it needs --mtp"
                        : !native_head.loaded() ? "it needs the native output head"
                        : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "hero generate: --prefill-head-alias is unavailable: %s\n", why);
            return 2;
        }
        if (!mtp.bind(wt, &native_head, nullptr, err)) {
            std::fprintf(stderr, "hero generate: --prefill-head-alias: %s\n", err.c_str());
            return 1;
        }
        native_head.unload();
        prefill_head_alias_bound = true;
        std::fprintf(stderr, "hero generate: --prefill-head-alias: the %llu-byte output head is prompt workspace\n",
                     (unsigned long long) native_head.weight_bytes());
    }

    for (int r = 1; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && !early_remote) {
        double free_gib = 0;
        if (!hero::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }

    hero::core::FileExpertSource src;
    {

        int dev = 0;
        cudaDeviceProp p{};
        const bool named = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!named) cudaGetLastError();
        const char* name = named && p.name[0] ? p.name : "(an unnamed GPU)";
#if defined(HERO_USE_HIP)
        std::fprintf(stderr, "hero generate: GPU %d: %s (%s)\n", dev, name, named ? p.gcnArchName : "?");

        if (named) g_warm_thr = std::thread([dev] { hero::prefill::warm_gemm_libraries(dev); });

#if defined(_WIN32)

        if (HMODULE h = GetModuleHandleA("amdhip64_7.dll")) {
            char path[MAX_PATH] = {};
            if (GetModuleFileNameA(h, path, MAX_PATH) > 0) {
                std::fprintf(stderr, "hero generate: HIP runtime %s\n", path);

                char exe[MAX_PATH] = {};
                if (GetModuleFileNameA(nullptr, exe, MAX_PATH) > 0) {
                    std::string beside(exe);
                    const size_t cut = beside.find_last_of("\\/");
                    beside = (cut == std::string::npos ? std::string() : beside.substr(0, cut + 1)) + "amdhip64_7.dll";
                    if (GetFileAttributesA(beside.c_str()) != INVALID_FILE_ATTRIBUTES &&
                        _stricmp(beside.c_str(), path) != 0) {
                        std::fprintf(stderr, "hero generate: WARNING: the HIP runtime in use is not the bundled one beside "
                                             "the engine (%s): if prompts fail with hipErrorInvalidDeviceFunction, tell the "
                                             "maintainers with this log (#1261)\n",
                                     beside.c_str());

                        SetLastError(0);
                        HMODULE probe = LoadLibraryExA(beside.c_str(), nullptr,
                                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                        const DWORD le = probe != nullptr ? 0 : GetLastError();
                        if (probe != nullptr) FreeLibrary(probe);
                        std::fprintf(stderr, "hero generate: the bundled runtime beside the engine %s (GetLastError %lu)%s\n",
                                     probe != nullptr ? "loads on its own" : "does NOT load", (unsigned long) le,
                                     le == 126 ? ": a DLL it imports is missing from the engine's folder (rocm_kpack.dll, "
                                                 "msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll); run START-HERE.bat "
                                                 "again (0.1.40.3 and later copy them)" : "");
                    }
                }
            }
        }
#endif
#else
        std::fprintf(stderr, "hero generate: GPU %d: %s, compute capability %d.%d%s\n", dev, name,
                     hero::cc_major_of(p.major), hero::cc_minor_of(p.minor),
                     hero::emulated_cc() ? " (HERO_EMULATE_CC: a test mode, the card is emulated)" : "");
#if !defined(HERO_HIP_GFX906) && !defined(HERO_GPU_METAL)
        {

            int rt = 0;
            if (cudaRuntimeGetVersion(&rt) == cudaSuccess && rt / 1000 != CUDART_VERSION / 1000)
                std::fprintf(stderr, "hero generate: WARNING: this engine was compiled with CUDA %d.%d headers but "
                                     "loaded a CUDA %d.%d runtime (libcudart): GPU properties can read wrong and some "
                                     "kernels go unused. Rebuild it against one toolkit (cmake -DCUDAToolkit_ROOT=<the "
                                     "toolkit>, with its libcudart.so present) (#542)\n",
                             CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10, rt / 1000, rt % 1000 / 10);
        }
#endif
#endif
        const std::string e = hero::core::device_code_error();
        if (!e.empty()) {
            std::fprintf(stderr, "hero generate: this engine has no code for %s (sm_%d%d): %s - rebuild it for this "
                                 "card (setup does: START-HERE.bat --setup)\n", name, p.major, p.minor, e.c_str());
            return 1;
        }
    }
    hero::core::ArenaExpertSource arena_src;
    hero::core::ExpertSource* srcp = nullptr;
    if (o.mmap_experts) {

        src.set_gguf(o.native_preset);
        if (const char* v = std::getenv("HERO_FETCH_THREADS"); v != nullptr && std::atoi(v) > 0)
            src.set_fetch_threads(std::atoi(v));
        if (!src.open(o.pack, g.n_layers, g.n_expert, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: experts via mmap (--mmap-experts; %s)\n",
                     src.gguf_mode() ? "the GGUF shards in place, no experts.bin" : "the A/B arm of R2.1");

        if (o.resident_budget > 0) {
            std::string why;
            const bool ub = src.set_unbuffered(o.resident_budget, why);
            std::fprintf(stderr, "hero generate: the file tier reads %s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", why.c_str());
        } else if (const char* env = std::getenv("HERO_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0' &&
                   env[0] != '0') {
            std::fprintf(stderr, "hero generate: the file tier reads through the file cache (HERO_UNBUFFERED_LOAD=%s "
                                 "ignored: without --resident-budget-gib the file cache holds the experts)\n", env);
        }
#if defined(_WIN32)

        if (o.resident_cpu_experts && !src.unbuffered()) {
            std::string why;
            if (src.begin_startup_unbuffered(why))
                std::fprintf(stderr, "hero generate: the GPU cache's fill and the RAM copy read unbuffered (%s)\n",
                             why.c_str());
            else if (why.find("HERO_STARTUP_UNBUFFERED") == std::string::npos)
                std::fprintf(stderr, "hero generate: the GPU cache's fill and the RAM copy read through the mapping "
                                     "(%s)\n", why.c_str());
        }
#endif

        const char* io_pf_env = std::getenv("HERO_IO_PREFETCH");
        const bool io_pf_default = (io_pf_env == nullptr || io_pf_env[0] == '\0') && src.linux_io_defaults();
#if defined(__linux__)
        if ((io_pf_env == nullptr || io_pf_env[0] == '\0') && !io_pf_default && !src.linux_file_defaults() && !src.unbuffered())
            std::fprintf(stderr, "hero generate: file tier (experts.bin): io prefetch stays off by default here: the page cache has room "
                                 "for %.0f%% of the experts (it helps from 55%%: 32 GB-class RAM, decode +20..34%% measured); "
                                 "HERO_IO_PREFETCH=1 turns it on anyway\n", src.cache_room_ratio() * 100.0);
#endif
        if (!timeline.lfu && (io_pf_default || (io_pf_env != nullptr && std::atoi(io_pf_env) != 0))) {
            const char* th = std::getenv("HERO_IO_PF_THREADS");
            src.set_io_prefetch(true, th != nullptr ? std::atoi(th) : 0);
            if (src.io_prefetch() && io_pf_default) {
                const char* cv = std::getenv("HERO_COLD_OVERLAP");
                std::fprintf(stderr, "hero generate: file tier (Linux defaults, %s): page-cached experts "
                                     "computed from the mapping (HERO_COLD_OVERLAP=%s), io prefetch with whole-blob preads on %s I/O threads, "
                                     "the decode's read-ahead %s; off: HERO_COLD_OVERLAP=0, HERO_IO_PREFETCH=0, "
                                     "HERO_IO_PF_GATE=0\n",
                             src.linux_file_defaults() ? "the GGUF read in place" : "experts.bin: its pages are read from the mapping as they are",
                             cv != nullptr && cv[0] != '\0' ? cv : (src.linux_file_defaults() ? "4" : "0"), th != nullptr ? th : "8",
                             src.gate_on() ? "only while the page cache has room for it and it pays (HERO_IO_PF_GATE=1)"
                                           : "always (HERO_IO_PF_GATE=0)");
            } else if (src.io_prefetch())
                std::fprintf(stderr, "hero generate: file tier io prefetch ON (HERO_IO_PREFETCH=1): whole-blob preads, "
                                     "the layer's uncached experts and the predicted ones read by %s I/O threads (HERO_IO_PF_THREADS, default 8)%s\n",
                             th != nullptr ? th : "8", src.gate_on() ? "; the decode's read-ahead gated (HERO_IO_PF_GATE=0: always)" : "");
            if (src.io_prefetch() && src.io_sched())
                std::fprintf(stderr, "hero generate: io prefetch scheduling ON (HERO_IO_PF_SCHED=1): a deadline per read, "
                                     "confidence admission (HERO_IO_PF_MINCONF), a per-window byte budget (HERO_IO_PF_BUDGET_MB / _FRAC)\n");
            if (!src.io_prefetch() && !io_pf_default)
                std::fprintf(stderr, "hero generate: HERO_IO_PREFETCH=1 is not available here (Linux mapped file tier "
                                     "only, not with unbuffered reads); the file tier reads as before\n");
            if (src.io_prefetch()) {
                const char* st = std::getenv("HERO_IO_PF_STAGE");
                if (st != nullptr && std::atoi(st) != 0)
                    std::fprintf(stderr, "hero generate: note: HERO_IO_PF_STAGE=1 (staging) measured faster only on a 32 GB-class "
                                         "box (+25%% on an RTX 3060, 32 GB); it was slower at 16 GB and on an iGPU (docs/DETAILS.md, file tier I/O)\n");
#if defined(HERO_USE_HIP)
                int igpu_dev = 0;
                cudaDeviceProp igpu_p{};
                if (cudaGetDevice(&igpu_dev) == cudaSuccess && cudaGetDeviceProperties(&igpu_p, igpu_dev) == cudaSuccess &&
                    igpu_p.integrated != 0 && o.adapt_every > 0 && o.adapt_swaps > 0)
                    std::fprintf(stderr, "hero generate: WARNING: HERO_IO_PREFETCH=1 with the adaptive tier on an AMD iGPU (%s): "
                                         "GPU resets were seen with this combination under memory pressure (Radeon 780M); "
                                         "--adapt-every 100000 avoided them. Continuing as asked.\n", igpu_p.gcnArchName);
                else
                    (void) cudaGetLastError();
#endif
            }
        } else if (const char* sv = std::getenv("HERO_IO_STATS"); sv != nullptr && std::atoi(sv) != 0) {
            src.set_io_stats(true);
        }
        srcp = &src;
    } else {
        arena_src.set_gguf(o.native_preset);

        const int pin_env = hero::core::arena_pin_cap_gib();
        const bool pin_wddm_cap = pin_env < 0 && (o.expert_cache_remote[0] > 0 || multi_gpu) && under_wddm();
        const uint64_t pin_limit = pin_env >= 0 ? (uint64_t) pin_env << 30 : pin_wddm_cap ? (8ull << 30) : 0;
        if (pin_env >= 0)
            std::fprintf(stderr, "hero generate: HERO_ARENA_PIN_GIB=%d: %s\n", pin_env,
                         pin_env == 0 ? "the whole expert arena is pinned" : "the expert arena's pinning is capped");
        else if (pin_wddm_cap)
            std::fprintf(stderr, "hero generate: multi-GPU under WDDM: at most 8 GiB of the expert arena is pinned "
                                 "(HERO_ARENA_PIN_GIB changes it)\n");

        std::vector<std::pair<int32_t, int32_t>> pin_cand;
        size_t pin_nonres = 0;
        if (const char* pn = std::getenv("HERO_PIN_BY_NEED"); pn != nullptr && pn[0] != '\0' && pn[0] != '0') {
            const char* off_why = profile.empty() ? "it needs --expert-profile (the ranking)"
                                : multi_gpu || o.peer_device >= 1 ? "not with a layer split or a peer GPU"
                                : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                              [](int n) { return n > 0; }) ? "not with helper caches on other GPUs"
                                : nullptr;
            if (off_why != nullptr) {
                std::fprintf(stderr, "hero generate: pin by need: off (%s); the prefix pinning stays\n", off_why);
            } else {
                const auto& pl = hero::kernels::cpu::expert_layout();
                size_t skip = profile.size();
                if (const char* sk = std::getenv("HERO_PIN_BY_NEED_SKIP"); sk != nullptr && sk[0] != '\0') {
                    skip = std::min<size_t>(profile.size(), (size_t) std::max<long long>(std::atoll(sk), 0));
                } else {

                    uint64_t cap_bytes;
                    if (o.expert_cache > 0) {
                        cap_bytes = (uint64_t) o.expert_cache * nibble_max_slot_bytes();
                    } else {
                        const int64_t pf_mib = (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
                        int64_t mtp_b = (!o.mtp.empty() && native_head.loaded())
                                            ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) : 0;
#if defined(HERO_HAVE_DFLASH2)
                        if (use_df2 && native_head.loaded()) mtp_b += (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) + (48 << 20);
#endif
                        if (stages.empty())
                            for (const auto& d : slot_mtp) mtp_b += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
                        const int64_t pipe_b = o.pipeline_windows <= 0 ? 0
                            : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) gdn_snapshot_bytes(ss) : 0);
                        const int64_t room = (int64_t) hero::core::device_free_bytes() -
                                             ((((int64_t) o.vram_reserve_mib + pf_mib) << 20) + mtp_b + pipe_b);
                        cap_bytes = room > 0 ? (uint64_t) room : 0;
                    }
                    cap_bytes = cap_bytes / 100 * 98;
                    uint64_t used = 0;
                    skip = 0;
                    for (const auto& pr : profile) {
                        const uint64_t b = pl.native ? (nib::slot_bytes(pr.first) + 255) / 256 * 256 : (uint64_t) pl.max_blob;
                        if (used + b > cap_bytes) break;
                        used += b;
                        ++skip;
                    }
                }
                std::vector<uint8_t> seen((size_t) (g.n_layers * g.n_expert), 0);
                for (const auto& pr : profile)
                    if (pr.first >= 0 && pr.first < g.n_layers && pr.second >= 0 && pr.second < g.n_expert)
                        seen[(size_t) (pr.first * g.n_expert + pr.second)] = 1;
                pin_cand.assign(profile.begin() + (long) skip, profile.end());
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (!seen[(size_t) (l * g.n_expert + e)]) pin_cand.emplace_back((int32_t) l, (int32_t) e);
                pin_nonres = pin_cand.size();

                pin_cand.insert(pin_cand.end(), profile.begin(), profile.begin() + (long) skip);
                std::fprintf(stderr, "hero generate: pin by need: %zu of the %zu ranked pairs taken as GPU-resident "
                                     "(HERO_PIN_BY_NEED_SKIP=<n> sets it), %zu candidates to pin\n",
                             skip, profile.size(), pin_nonres);
                arena_src.set_pin_priority(pin_cand, pin_nonres);
            }
        }

        hero::core::pin_reserve_take();
        const bool arena_ok = arena_src.open(o.pack, g.n_layers, g.n_expert, 6, err, pin_limit,
                                             o.shared_expert_arena);
        hero::core::pin_note_arena(arena_src.pinned_arena_bytes());
        hero::core::pin_sim_report("after the expert arena");
        hero::core::pin_reserve_release_soft();
        if (!arena_ok) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        if (!pin_cand.empty()) {
            const auto& pl = hero::kernels::cpu::expert_layout();
            uint64_t cand_b = 0, pin_b = 0;
            for (size_t ci = 0; ci < pin_nonres; ++ci) {
                const auto& pr = pin_cand[ci];
                const uint64_t b = pl.blob_bytes(pr.first);
                cand_b += b;
                if (arena_src.pinned(pr.first, pr.second)) pin_b += b;
            }
            int64_t pcie_layers = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) pcie_layers += arena_src.pcie_layer(l) ? 1 : 0;
            std::fprintf(stderr, "hero generate: pin by need: %zu ranges, %.2f GiB pinned, %.1f %% of the non-resident "
                                 "experts (%lld of %lld layers have a PCIe share)\n",
                         arena_src.pin_ranges(), (double) pin_b / 1073741824.0,
                         cand_b > 0 ? 100.0 * (double) pin_b / (double) cand_b : 0.0, (long long) pcie_layers,
                         (long long) g.n_layers);
        }
        if (!arena_src.ram_warning().empty())
            std::fprintf(stderr, "hero generate: WARNING: %s\n", arena_src.ram_warning().c_str());
        std::fprintf(stderr, "hero generate: expert arena: %s\n", arena_src.note().c_str());
        std::fprintf(stderr, "hero generate: loaded %.2f GiB at %.2f GiB/s\n",
                     (double) hero::kernels::cpu::expert_layout().total / (1024.0 * 1024 * 1024),
                     arena_src.load_gib_per_second());

#ifdef _WIN32
        if (arena_src.load_gib_per_second() > 0.0 && arena_src.load_gib_per_second() < 0.2) {
            std::fprintf(stderr,
                         "hero generate: hint: ~24x below what this hardware streams from a normal "
                         "launch. If HERO is started by Task Scheduler or a service, register the task "
                         "with Priority 4 (Normal) and 'Run with highest privileges' - the scheduler's "
                         "defaults (Below normal + a least-privilege token) throttle the load. See "
                         "docs/DETAILS.md ('Running it at startup').\n");
        }
#endif
        srcp = &arena_src;
    }
#if defined(__linux__)

    if (const char* e = std::getenv("HERO_ADAPT_CALLBACK_WARMUP"); !(e && e[0] == '0')) {

        if (cudaLaunchHostFunc(nullptr, [](void*) {}, nullptr) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "hero generate: could not warm up the GPU host-callback thread (continuing)\n");
        } else {
            std::fprintf(stderr, "hero generate: GPU host-callback thread started before host-core pinning\n");
        }
    }
#endif
    if (o.pool_measure)
        o.pool_affinity = measure_pool_affinity(srcp, o.pool_workers, !o.no_host_worker, o.pool_tasks);
    hero::kernels::cpu::ExpertPool pool(o.pool_workers, true, !o.no_host_worker,
                                        o.pool_affinity, o.pool_tasks);
    std::fprintf(stderr, "hero generate: CPU pool tasks/phase: %d%s, participating threads: %d\n",
                 o.pool_tasks ? o.pool_tasks : 3 * (pool.workers() + (pool.host_works() ? 1 : 0)),
                 o.pool_tasks ? " (capped by rows)" : " (automatic)",
                 pool.workers() + (pool.host_works() ? 1 : 0));
    if (pool.plan_limit()[0] != '\0' && !pool.explicit_cores())
        std::fprintf(stderr, "hero generate: CPU pool: %d workers by default (%d physical cores, %d logical processors; bounded by %s)\n",
                     pool.workers(), pool.plan_cores(), pool.plan_logical(), pool.plan_limit());
    if (srcp == &arena_src && hero::kernels::cpu::active_numa_split().on && !hero::kernels::cpu::active_numa_split().test)
        std::fprintf(stderr, "hero generate: NUMA split on, but this model's experts come from the arena path: memory is "
                             "not placed per node (known limitation)\n");
    if (pool.is_hybrid() && pool.affinity() != hero::kernels::cpu::PoolAffinity::All) {
        const char* aff_str = pool.affinity() == hero::kernels::cpu::PoolAffinity::PCores ? "p-cores" :
                              pool.affinity() == hero::kernels::cpu::PoolAffinity::All ? "all" : "auto";
        std::fprintf(stderr, "hero generate: hybrid CPU detected (%d P-cores / %d threads, %d E-cores), pool workers: %d, affinity: %s\n",
                     pool.p_cores(), pool.p_threads(), pool.e_cores(), pool.workers(), aff_str);
    }
    {
        const hero::kernels::cpu::CpuTopology ht = hero::kernels::cpu::detect_cpu_topology(true, o.pool_affinity);

        const std::vector<int>& wc = pool.worker_cores();
        std::string on;
        for (int i = 0; i < pool.workers() && i < (int) wc.size(); ++i)
            on += (i > 0 ? "," : "") + std::to_string(wc[(size_t) i]);
        std::fprintf(stderr, "hero generate: %d pool workers on logical processors %s, the host thread on %d%s "
                             "(--host-core %s)\n", pool.workers(), on.c_str(), ht.host_core,
                     pool.host_works() ? " (draining too)" : "",
                     hero::kernels::cpu::host_core_setting() == hero::kernels::cpu::HostCore::Last      ? "last"
                     : hero::kernels::cpu::host_core_setting() == hero::kernels::cpu::HostCore::Sibling ? "sibling"
                                                                                                             : "first");

        std::fprintf(stderr, "hero generate: %s\n", pool.placement_line().c_str());

        const size_t nw = std::min<size_t>((size_t) pool.workers(), wc.size());
        std::fprintf(stderr, "%s\n",
                     hero::aux_cpus::set_topology(ht.host_core, std::vector<int>(wc.begin(), wc.begin() + (long) nw)).c_str());
    }
    if (o.no_ple_prefetch) hero::kernels::ple_prefetch_enable(false);

    mem_mark("the weights, the session and the drafter");
    hero::core::ExpertCache xcache;

    const bool auto_cache = o.expert_cache < 0;
    bool reserve_adapted = false;

    const int64_t pipe_first = o.pipeline_windows <= 0 ? 0
        : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) gdn_snapshot_bytes(ss) : 0);
    if (pipe_first > 0)
        std::fprintf(stderr, "hero generate: --pipeline-windows %d: %lld MiB of CUDA0 kept out of the expert cache "
                             "(the second verifier%s)\n", o.pipeline_windows, (long long) (pipe_first >> 20),
                     o.pipeline_windows >= 2 ? ", the GDN snapshots" : "");

    auto owned_prefill_mib = [&]() -> int64_t {
        if (!(o.prefill_chunk > 0 && !pf_borrow)) return 0;
        static const bool exact = [] { const char* v = std::getenv("HERO_OWNED_PRICE"); return v != nullptr && std::string(v) == "exact"; }();
        if (!exact) return 160 + (o.prefill_chunk * 680) / 1024;
        const int64_t mib = ((int64_t) hero::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) + (1 << 20) - 1) >> 20;
        std::fprintf(stderr, "hero generate: HERO_OWNED_PRICE=exact: the prompt path's own buffers for a %lld-token chunk: %lld MiB (the 0.1.39 rule: %lld MiB)\n",
                     (long long) o.prefill_chunk, (long long) mib, (long long) (160 + (o.prefill_chunk * 680) / 1024));
        return mib + 64;
    };
    if (o.expert_cache < 0) {
        size_t free_b = 0, total_b = 0;
        free_b = hero::core::device_free_bytes(); (void) total_b;
        if (free_b == 0 && o.prefill_head_alias) {
            (void) cudaGetLastError();
            free_b = hero::core::device_free_bytes();
        }
#if defined(HERO_USE_HIP) && !defined(_WIN32)
        {

            cudaDeviceProp up{};
            int ud = 0;
            hero::core::detail::HostMemory uh{};
            if (cudaGetDevice(&ud) == cudaSuccess && cudaGetDeviceProperties(&up, ud) == cudaSuccess && up.integrated &&
                hero::core::detail::host_available_memory(uh)) {
                const uint64_t reserve = hero::core::uma_desktop_reserve_bytes(hero::platform::total_physical_memory());
                const uint64_t room = hero::core::uma_cache_room_bytes((uint64_t) uh.available, reserve);
                if (reserve > 0 && room < (uint64_t) free_b) {
                    std::fprintf(stderr, "hero generate: expert cache auto: this GPU shares system RAM: %.2f GiB free on the GPU, but the OS has "
                                         "%.2f GiB available; %.2f GiB stay for the desktop, so the cache is sized from %.2f GiB "
                                         "(HERO_UMA_RESERVE_GIB changes the reserve, --expert-cache N sets the cache)\n",
                                 (double) free_b / 1073741824.0, (double) uh.available / 1073741824.0,
                                 (double) reserve / 1073741824.0, (double) room / 1073741824.0);
                    free_b = (size_t) room;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif

        constexpr int kWddmAutoReserveMib = 2560;
        if (!o.vram_reserve_given && o.vram_reserve_mib < kWddmAutoReserveMib) {
#if defined(_WIN32) && defined(HERO_USE_HIP)
            size_t fb_now = 0, tb_now = 0;

            if (cudaMemGetInfo(&fb_now, &tb_now) == cudaSuccess && tb_now >= (15ull << 30)) {
                std::fprintf(stderr, "hero generate: expert cache auto: Windows keeps %d MiB free after the cache on a card "
                                     "this size (the default %d MiB left 323 MiB on a 20 GB card and Windows paged, #1376); "
                                     "--vram-reserve-mib N sets it\n", kWddmAutoReserveMib, o.vram_reserve_mib);
                o.vram_reserve_mib = kWddmAutoReserveMib;
            }
#endif
        }
        const int64_t prefill_mib = owned_prefill_mib();

        int64_t mtp_bind = (!o.mtp.empty() && native_head.loaded())
                               ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab)
                               : (mtp_first && last_st->head.loaded()) ? (int64_t) mtp.bind_bytes(last_st->head.row_bytes(), n_vocab) : 0;

        if (stages.empty())
            for (const auto& d : slot_mtp)
                mtp_bind += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
#if defined(HERO_HAVE_DFLASH2)
        if (use_df2 && native_head.loaded()) mtp_bind += (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) + (48 << 20);
#endif
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
        const int64_t blob = (int64_t) nibble_max_slot_bytes();
        int64_t slots = ((int64_t) free_b - reserve) / blob;
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
#if defined(HERO_GPU_METAL)

        constexpr int64_t kMetalAutoCacheSlots = 1500;
        if (slots > kMetalAutoCacheSlots) {
            std::fprintf(stderr, "hero generate: expert cache auto: %d slots, not %lld: on a Mac the engine reads its experts from its own arena and "
                                 "this cache would only hold memory the arena and the prompt buffers need (--expert-cache N sets it)\n",
                         (int) kMetalAutoCacheSlots, (long long) slots);
            slots = kMetalAutoCacheSlots;
        }
#endif
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        std::fprintf(stderr, "hero generate: expert cache auto: %.2f GiB free, %d MiB reserved (+%lld MiB for the "
                             "draft head) -> %d slots\n",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, (long long) (mtp_bind >> 20), o.expert_cache);
#if defined(HERO_USE_HIP) && !defined(_WIN32)

        {
            cudaDeviceProp apu_prop{};
            int apu_dev = 0;
            hero::core::detail::HostMemory hm{};
            if (cudaGetDevice(&apu_dev) == cudaSuccess && cudaGetDeviceProperties(&apu_prop, apu_dev) == cudaSuccess &&
                apu_prop.integrated && hero::core::detail::host_available_memory(hm)) {
                const int64_t host_headroom = (int64_t) hero::core::uma_desktop_reserve_bytes(hero::platform::total_physical_memory());
                const int64_t cache_b = (int64_t) o.expert_cache * blob;
                if (cache_b > (int64_t) hm.available - host_headroom)
                    std::fprintf(stderr, "hero generate: WARNING: this GPU shares system RAM, and the cache above (%.2f GiB) is "
                                         "more than the host memory available now (%.2f GiB) less 4 GiB for the OS: the system may "
                                         "run out of memory; --expert-cache N sets the cache by hand\n",
                                 (double) cache_b / 1073741824.0, (double) hm.available / 1073741824.0);
            }
        }
#endif

        constexpr int kSmallReserveMib = 300;
        const int64_t min_slots = (o.prefill_chunk > 0 && pf_borrow)
            ? ((int64_t) hero::prefill::Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + 128 : 1;
        if (o.expert_cache < min_slots && !o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib) {

            const int64_t fit_mib = ((int64_t) free_b - mtp_bind - pipe_first - min_slots * blob) / (1 << 20) - prefill_mib;
            if (fit_mib >= kSmallReserveMib) {
                const int r = (int) std::min<int64_t>(fit_mib, o.vram_reserve_mib);
                int64_t s2 = ((int64_t) free_b - ((((int64_t) r + prefill_mib) << 20) + mtp_bind + pipe_first)) / blob;
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                std::fprintf(stderr, "hero generate: expert cache auto: the %d MiB reserve leaves too few slots on "
                                     "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots\n",
                             o.vram_reserve_mib, (long long) min_slots, r, (long long) s2);
                o.vram_reserve_mib = r;
                o.expert_cache = (int) s2;
                reserve_adapted = true;
            }
        }
        if (o.expert_cache == 0) {

            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = (((int64_t) at_reserve + prefill_mib) << 20) + mtp_bind + pipe_first + min_slots * blob;
            const int64_t short_mib = std::max<int64_t>(1, (need_b - (int64_t) free_b + (1 << 20) - 1) >> 20);
            const int64_t session_mib =
                (int64_t) (hero::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20);
            const std::string reserve_tip =
                o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib
                    ? ", a smaller --vram-reserve-mib (" + std::to_string(o.vram_reserve_mib) + " now; " +
                          std::to_string(kSmallReserveMib) + " is enough on a small card)"
                    : std::string();
            std::fprintf(stderr, "hero generate: no VRAM is left for the expert cache: it needs at least %lld slots "
                                 "(%lld MiB), about %lld MiB more than this card has free. To make room: a smaller "
                                 "--max-context (the session, mostly its KV cache, takes %lld MiB at %lld tokens), "
                                 "--kv q4_0, the English draft subset (setup --draft-vocab en; the draft head takes "
                                 "%lld MiB now)%s, images on the CPU, or close other programs that use the GPU\n",
                         (long long) min_slots, (long long) ((min_slots * blob) >> 20), (long long) short_mib,
                         (long long) session_mib, (long long) o.max_context, (long long) (mtp_bind >> 20),
                         reserve_tip.c_str());
        }
    } else if (multi_gpu && o.expert_cache > 0) {

        size_t free_b = 0, total_b = 0;
        free_b = hero::core::device_free_bytes(); (void) total_b;
        const int64_t prefill_mib = owned_prefill_mib();
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + pipe_first;
        const int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) nibble_max_slot_bytes(), 0);
        if (o.expert_cache > fit) {

            std::fprintf(stderr, "hero generate: WARNING: layer split: --expert-cache %d leaves no room for the "
                                 "prompt path's buffers (%lld MiB) and the %d MiB reserve on CUDA0: %lld slots instead "
                                 "(a smaller --vram-reserve-mib leaves more of them)\n", o.expert_cache,
                         (long long) prefill_mib, o.vram_reserve_mib, (long long) fit);
            o.expert_cache = (int) fit;
        }
    }

    std::vector<int64_t> sized_slots;
    uint64_t per_layer_bytes = 0;
    if (native_pack && o.expert_cache > 0 && o.expert_cache_per_layer) {
        const size_t free_b = hero::core::device_free_bytes();
        const auto& lay = hero::kernels::cpu::expert_layout();
        const int asked = o.expert_cache;
        const uint64_t budget = (uint64_t) asked * nibble_max_slot_bytes();
        size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        uint64_t sum = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            sum += (uint64_t) hero::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(l), slot_guard);
        int64_t q = sum > 0 ? (int64_t) (cap / sum) : 0;
        if (q > g.n_expert) q = g.n_expert;
        if (q > 0) {
            per_layer_bytes = sum;
            sized_slots.reserve((size_t) q * (size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int64_t b = (int64_t) nib::slot_bytes(l);
                for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
            }
            o.expert_cache = (int) sized_slots.size();
            std::fprintf(stderr, "hero generate: per-layer slots use each layer's blob: %d uniform slots "
                                 "(%.2f GiB) -> %d slots, %lld per layer (%.2f GiB)\n",
                         asked, (double) budget / 1073741824.0, o.expert_cache, (long long) q,
                         (double) ((uint64_t) q * per_layer_bytes) / 1073741824.0);
        }
    } else if (native_pack && o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        free_b = hero::core::device_free_bytes(); (void) total_b;
        const auto& lay = hero::kernels::cpu::expert_layout();

        const uint64_t budget = (uint64_t) o.expert_cache * ((nibble_max_slot_bytes() + 255) / 256 * 256);
        uint64_t used = 0;
        const size_t keep_free = ((size_t) o.vram_reserve_mib << 20) + (size_t) pipe_first;
        size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (uint64_t) hero::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard);
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) nib::slot_bytes(pr.first));
        }

        if (!auto_cache && o.expert_cache > 0 && sized_slots.size() == profile.size() && (size_t) o.expert_cache > profile.size())
            std::fprintf(stderr, "hero generate: WARNING: --expert-cache %d is more than the %zu pairs of the profile %s: "
                                 "%zu slots (the profile is the ceiling on a native pack; a profile that ranks every "
                                 "(layer, expert) pair lifts it - tools/make_profile.py)\n", o.expert_cache,
                         profile.size(), o.expert_profile.c_str(), profile.size());
        o.expert_cache = (int) sized_slots.size();
    }

    if (o.vram_elastic) {
        const char* why = !o.serve ? "it works between requests of --serve"
                        : multi_gpu ? "a layer split has a cache per GPU"
                        : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                      [](int n) { return n > 0; }) ? "the helper caches on other GPUs"
                        : o.vram_segment_mib < 64 ? "--vram-segment-mib is below 64" : nullptr;
#if defined(HERO_USE_HIP)
        if (why == nullptr) why = "it is NVIDIA-only for now";
#endif
        if (why != nullptr) {
            std::fprintf(stderr, "hero generate: --vram-elastic is off: %s\n", why);
            o.vram_elastic = false;
        } else {
            xcache.set_segment_bytes(o.vram_segment_mib << 20);
        }
    }

    xcache.set_slot_guard(slot_guard);
    if (slot_guard > 0 && o.expert_cache > 0) {
        if (!sized_slots.empty())
            std::fprintf(stderr, "hero generate: +%lld B guard per sized slot (HERO_MMQ_DIRECT)\n", (long long) slot_guard);
        else
            std::fprintf(stderr, "hero generate: uniform expert slots, no guard (HERO_MMQ_DIRECT): an expert is read "
                                 "in its slot where the slot's slack covers the over-read\n");
    }
    if (o.expert_cache > 0) {

        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (per_layer_bytes > 0) {

                const auto& lay = hero::kernels::cpu::expert_layout();
                int64_t q = keep_bytes / (int64_t) per_layer_bytes;
                if (q > g.n_expert) q = g.n_expert;
                sized_slots.clear();
                if (q <= 0) { o.expert_cache = 0; return false; }
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    const int64_t b = (int64_t) nib::slot_bytes(l);
                    for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
                }
                o.expert_cache = (int) sized_slots.size();
                return true;
            }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() &&
                       used + hero::core::ExpertCache::slot_stride(sized_slots[keep], slot_guard) <= keep_bytes)
                    used += hero::core::ExpertCache::slot_stride(sized_slots[keep++], slot_guard);
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) hero::kernels::cpu::expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) hero::kernels::cpu::expert_layout().max_blob;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += hero::core::ExpertCache::slot_stride(s, slot_guard);
            return b;
        };

        int fake_fails = std::getenv("HERO_TEST_CACHE_FAIL") ? std::atoi(std::getenv("HERO_TEST_CACHE_FAIL")) : 0;
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: cudaMalloc failed: out of memory (HERO_TEST_CACHE_FAIL)";
            } else {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) hero::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {

                char commit[96] = "";
#if defined(_WIN32)
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof ms;
                if (GlobalMemoryStatusEx(&ms))
                    std::snprintf(commit, sizeof commit, " (Windows has %.1f GiB of commit left: RAM + page file)",
                                  (double) ms.ullAvailPageFile / 1073741824.0);
#endif
                if (auto_cache && failed < 8 && shrink_to(cache_bytes() / 4 * 3)) {
                    ++failed;
                    std::fprintf(stderr, "hero generate: %s%s; trying a smaller expert cache: %d slots\n", err.c_str(),
                                 commit, o.expert_cache);
                    continue;
                }
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
#if defined(_WIN32)
                std::fprintf(stderr, "hero generate: on Windows the graphics card's memory also needs room in the page "
                                     "file: set it to \"System managed\" (System > About > Advanced system settings > "
                                     "Performance > Advanced > Virtual memory), or lower --expert-cache\n");
#endif
                return 1;
            }
            if (!auto_cache || attempt - failed >= 6) break;
            cudaMemset(xcache.device_slot(0), 0, (size_t) xcache.bytes());
            cudaDeviceSynchronize();
            size_t free_b = 0, total_b = 0;
            free_b = hero::core::device_free_bytes(); (void) total_b;
            const int64_t want = ((int64_t) o.vram_reserve_mib << 20) + pipe_first;
            if ((int64_t) free_b >= want - (64ll << 20)) break;

            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "hero generate: only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), o.vram_reserve_mib);
            xcache.close();
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            std::fprintf(stderr, "hero generate: expert cache: %d slots (%.2f GiB) after %d smaller tries - a bigger "
                                 "page file lets it use more of the free VRAM\n",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed);
    }
    if (o.expert_cache > 0) {
        std::fprintf(stderr, "hero generate: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        mem_mark("opening the expert cache");
        xcache.set_per_layer_admission(o.expert_cache_per_layer);

        std::fprintf(stderr,
                     "hero generate: the GPU computes the experts in the cache; it rounds differently from the CPU,\n"
                     "                 so a reply can differ slightly from a run without the cache (same quality:\n"
                     "                 bench/results/2026-09-27-cache-parity).\n");
        if (o.expert_cache_per_layer) {
            int64_t lo = 0, hi = 0;
            xcache.layer_slot_range(0, lo, hi);
            std::fprintf(stderr, "                 R4.2g PER-LAYER: each layer owns %lld slots (%lld..%lld).\n",
                         (long long) (hi - lo), (long long) lo, (long long) (hi - 1));
        } else if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }

    int64_t prefilled = 0;

    NibbleCache nib_x;
    std::vector<NibbleCache> nib_st;
    nib_st.reserve(stages.size());
    if (!profile.empty() && srcp != nullptr) {

        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());

        std::future<void> ahead;
        auto read_batch = [&](int64_t at) { src.prefetch_pairs(profile.data() + at, std::min<int64_t>(64, want - at)); };

        int64_t fill_ahead = 0;
        if (!per_layer && srcp == &src && !src.unbuffered()) {
            const char* v = std::getenv("HERO_FILL_AHEAD");
            fill_ahead = v == nullptr ? 256 : std::max(0, std::atoi(v));
            if (fill_ahead > 0 && !src.advise_pairs(profile.data(), std::min<int64_t>(fill_ahead, want))) fill_ahead = 0;
            std::fprintf(stderr, "hero generate: the profile fill asks for %lld pairs ahead (HERO_FILL_AHEAD)\n",
                         (long long) fill_ahead);
        }
        const auto fill_t0 = std::chrono::steady_clock::now();
        uint64_t fill_bytes = 0;
        if (nib::any_on()) {
            int64_t conv = 0;
            for (int64_t i = 0; i < want; ++i) conv += nib::layer(profile[(size_t) i].first).on ? 1 : 0;
            if (conv > 0 && !nib_x.begin(xcache, conv, err)) {
                std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: %s\n", err.c_str());
                return 1;
            }
        }
        for (int64_t i = 0; i < want; ++i) {
            if (!per_layer && srcp == &src && src.unbuffered() && i % 64 == 0) {
                if (ahead.valid()) ahead.get();
                else read_batch(i);
                if (i + 64 < want) ahead = std::async(std::launch::async, [&read_batch](int64_t b) { hero::aux_cpus::pin_current_thread(); read_batch(b); }, i + 64);
            }
            if (fill_ahead > 0 && i + fill_ahead < want) (void) src.advise_pairs(profile.data() + i + fill_ahead, 1);
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == hero::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            const uint8_t* b = srcp->blob_stable(profile[(size_t) i].first, profile[(size_t) i].second);
            const bool nib_pair = nib_x.active() && nib::layer(profile[(size_t) i].first).on;
            if (b == nullptr || !(nib_pair ? nib_x.add(profile[(size_t) i].first, profile[(size_t) i].second, slot, b, err)
                                           : xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first)))) {
                std::fprintf(stderr, "hero generate: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            fill_bytes += hero::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
            ++prefilled;
        }
        if (nib_x.active() && !nib_x.finish(err)) {
            std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA0: %s\n", err.c_str());
            return 1;
        }
        const double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_t0).count();

        if (prefilled > 0 && !nib::layer(profile[0].first).on &&
            !xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                srcp->blob_stable(profile[0].first, profile[0].second), err,
                                (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(profile[0].first))) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        if (nib_x.active() && nib_x.n > 0) {

            size_t c = 0;
            while (c < (size_t) want && !nib::layer(profile[c].first).on) ++c;
            if (!nib_x.check(profile[c].first, profile[c].second, srcp->blob_stable(profile[c].first, profile[c].second),
                             err)) {
                std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA0: %s\n", err.c_str());
                return 1;
            }
            std::set<int32_t> ls;
            for (const auto& pr : nib_x.pairs) ls.insert(pr.first);
            std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA0: %lld slots of %zu layers transcoded to 4-bit "
                                 "codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and compared, "
                                 "slot hashes recorded); layer %d expert %d read back\n", (long long) nib_x.n, ls.size(),
                         nib_x.seconds, (int) profile[c].first, (int) profile[c].second);
        }
        mem_mark("the profile fill");
        std::fprintf(stderr, "hero generate: pre-filled %lld of %lld slots from the profile in %.1f s (%.0f MB/s); "
                             "slot 0 verified\n",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), fill_s,
                     fill_s > 0 ? (double) fill_bytes / 1e6 / fill_s : 0.0);
        if (std::getenv("HERO_VERIFY_COMPLEMENT") != nullptr) {

            std::vector<std::pair<int32_t, int64_t>> sl;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (const int32_t s = xcache.slot_of(l, e); s >= 0)
                        sl.emplace_back(s, (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(l));
            std::sort(sl.begin(), sl.end());
            std::vector<uint64_t> sh(sl.size(), 0);
            std::atomic<size_t> next_slot{0};
            std::atomic<bool> copy_ok{true};
            auto hash_work = [&] {
                std::vector<uint8_t> hb;
                for (size_t i; (i = next_slot.fetch_add(1)) < sl.size();) {
                    hb.resize((size_t) sl[i].second);
                    if (cudaMemcpy(hb.data(), xcache.device_slot(sl[i].first), hb.size(), cudaMemcpyDeviceToHost) !=
                        cudaSuccess) copy_ok = false;
                    sh[i] = hero::core::fnv1a64(hb.data(), (uint64_t) hb.size());
                }
            };
            std::vector<std::thread> hth;
            for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
            hash_work();
            for (auto& t : hth) t.join();
            uint64_t h = hero::core::fnv1a64(nullptr, 0);
            for (size_t i = 0; i < sl.size(); ++i) {
                const int64_t v[2] = {(int64_t) sl[i].first, sl[i].second};
                h = hero::core::fnv1a64((const uint8_t*) v, sizeof v, h);
                h = hero::core::fnv1a64((const uint8_t*) &sh[i], sizeof sh[i], h);
            }
            std::fprintf(stderr, "hero generate: expert cache checksum %016llx (%zu slots%s)\n", (unsigned long long) h,
                         sl.size(), copy_ok ? "" : ", A READ-BACK FAILED");
        }
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = hero::kernels::cpu::expert_layout();

        const int64_t room = stage_room(st.dev, true, false);
        const hero::core::OnDevice on(st.dev);
        {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "hero generate: layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB\n",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = native_pack ? hero::core::ExpertCache::slot_stride((int64_t) nib::slot_bytes(pr.first), slot_guard)
                                          : (int64_t) lay.max_blob;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) nib::slot_bytes(pr.first));
        }

        bool stage_open = false;
        st.cache.set_slot_guard(slot_guard);
        for (int attempt = 0; !sized.empty(); ++attempt) {
            stage_open = native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                                     : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err);
            if (stage_open || attempt >= 3) break;
            (void) cudaGetLastError();
            const size_t keep = sized.size() * 9 / 10;
            std::fprintf(stderr, "hero generate: layer split, CUDA%d expert cache: %s; trying %zu of %zu slots "
                                 "(try %d of 3)\n", st.dev, err.c_str(), keep, sized.size(), attempt + 1);
            if (keep == 0) break;
            st.cache.close();
            sized.resize(keep);
        }
        if (!stage_open) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        NibbleCache& nib_c = nib_st.emplace_back();
        if (nib::any_on()) {
            int64_t conv = 0;
            for (const auto& pr : st.profile) conv += nib::layer(pr.first).on ? 1 : 0;
            if (conv > 0 && !nib_c.begin(st.cache, conv, err)) {
                std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
        }
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == hero::core::kNotResident) break;
            const uint8_t* b = srcp->blob_stable(pr.first, pr.second);
            const bool nib_pair = nib_c.active() && nib::layer(pr.first).on;
            if (b == nullptr || !(nib_pair ? nib_c.add(pr.first, pr.second, slot, b, err)
                                           : st.cache.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first)))) {
                std::fprintf(stderr, "hero generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                             st.dev, (long long) filled, err.c_str());
                return 1;
            }
            ++filled;
        }
        if (nib_c.active() && !nib_c.finish(err)) {
            std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }

        if (filled == 0 || (!nib::layer(st.profile[0].first).on &&
                            !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                  srcp->blob_stable(st.profile[0].first, st.profile[0].second), err,
                                                  (int64_t) lay.blob_bytes(st.profile[0].first)))) {
            std::fprintf(stderr, "hero generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         filled == 0 ? "nothing filled" : err.c_str());
            return 1;
        }
        if (nib_c.active() && nib_c.n > 0) {
            size_t c = 0;
            while (c < st.profile.size() && !nib::layer(st.profile[c].first).on) ++c;
            const auto& pc = st.profile[c];
            if (!nib_c.check(pc.first, pc.second, srcp->blob_stable(pc.first, pc.second), err)) {
                std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA%d: %s\n", st.dev, err.c_str());
                return 1;
            }
            std::set<int32_t> ls;
            for (const auto& pr : nib_c.pairs) ls.insert(pr.first);
            std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: CUDA%d: %lld slots of %zu layers transcoded to 4-bit "
                                 "codes (%.2f s; every item round-tripped, every slot's GGUF blocks rebuilt and compared, "
                                 "slot hashes recorded); layer %d expert %d read back\n", st.dev, (long long) nib_c.n,
                         ls.size(), nib_c.seconds, (int) pc.first, (int) pc.second);
        }
        std::fprintf(stderr, "hero generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        std::fprintf(stderr, "hero generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));
    if (nib::any_on()) {

        for (int64_t l = 0; l < g.n_layers; ++l) {
            const hero::core::ExpertCache* owner = &xcache;
            int owner_dev = 0;
            if (multi_gpu && !split_at.empty() && l >= split_at[0]) {
                owner = nullptr;
                for (const auto& stp : stages)
                    if (l >= stp->lb && l < stp->le) { owner = &stp->cache; owner_dev = stp->dev; }
            }
            int64_t missing = 0, first = -1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (owner == nullptr || owner->slot_of(l, e) == hero::core::kNotResident) {
                    if (first < 0) first = e;
                    ++missing;
                }
            if (missing > 0) {
                std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE refuses the start: layer %lld has %lld of its %lld "
                                     "experts out of CUDA%d's VRAM (expert %lld the first) - every expert must be resident "
                                     "(a profile that ranks every pair and room on the card; HERO_EXPERT_NIBBLE_SKIP="
                                     "<layers> keeps some layers' smaller GGUF slots)\n", (long long) l, (long long) missing,
                             (long long) g.n_expert, owner_dev, (long long) first);
                return 1;
            }
        }
        xcache.seal();
        for (auto& stp : stages) stp->cache.seal();
        std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: all %lld experts of all %lld layers are VRAM-resident; "
                             "the expert caches are sealed (nothing writes a slot from here on)\n",
                     (long long) g.n_expert, (long long) g.n_layers);
    }

    static const bool split_probe = [] {
        const char* v = std::getenv("HERO_LAYER_SPLIT_PROBE");
        return v == nullptr || v[0] != '0';
    }();
    if (multi_gpu && split_auto && split_probe && !split_at.empty()) {
        const int ns = (int) stages.size() + 1;
        const int64_t kPct = [] {
            const char* v = std::getenv("HERO_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v)
                     : (int64_t) (hero::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
        }();
        const int64_t c = 512;
        bool probe_ok = true;
        int probe_dev = 0;
        int64_t probe_need = 0, probe_fb = 0, probe_slots = 0, probe_est = 0;
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const hero::core::OnDevice on(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const hero::core::ExpertCache& xc = i == 0 ? xcache : stages[(size_t) i - 1]->cache;
            const uint64_t cn = hero::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[(size_t) i - 1]->ss, c);
            const int64_t slots = xc.slots();
            const uint64_t avg = slots > 0 ? xc.bytes() / (uint64_t) slots
                                           : (uint64_t) hero::kernels::cpu::expert_layout().max_blob;
            const int64_t slots_est = (int64_t) (((cn + 255) / 256 * 256 + avg - 1) / avg);
            const bool lends = slots > 0 && slots_est > 0 && slots_est + 128 <= slots && slots_est * 100 <= kPct * slots;
            if (lends) continue;
            if ((int64_t) cn + (512ll << 20) > (int64_t) fb) {
                probe_ok = false; probe_dev = dev; probe_need = (int64_t) cn; probe_fb = (int64_t) fb;
                probe_slots = slots; probe_est = slots_est;
                break;
            }
        }
        if (probe_ok) {
            std::fprintf(stderr, "hero generate: layer split auto: L2 probe: the split is startable on the live free figures\n");
        } else {
            std::fprintf(stderr, "hero generate: layer split auto: L2 probe: CUDA%d cannot start the prompt path: "
                                 "a 512-token chunk needs %lld MiB of its own buffers (+512 MiB headroom) with %lld MiB "
                                 "free, and its %lld-slot cache cannot lend it (needs %lld slots)\n",
                         probe_dev, (long long) (probe_need >> 20), (long long) (probe_fb >> 20),
                         (long long) probe_slots, (long long) probe_est);
            std::fprintf(stderr, "hero generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        }
    }

    std::array<hero::core::RemoteExperts, 3> remote_experts;
    std::unique_ptr<hero::core::RemoteExpertOpt> remote_opt;
    if (o.remote_expert_opt && o.expert_cache_remote[0] > 0) remote_opt = std::make_unique<hero::core::RemoteExpertOpt>();
    const bool multi_remote = o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
    if (o.expert_cache_remote[0] > 0) {
        if (o.expert_cache <= 0 || profile.empty() || o.no_pool) {
            std::fprintf(stderr, "hero generate: remote experts need --expert-profile, "
                                 "a CUDA0 expert cache and the expert pool\n");
            return 2;
        }
        std::vector<std::pair<int32_t, int32_t>> ranked = profile;
        if (!stages.empty()) {
            for (auto& st : stages)
                for (const auto& pr : st->profile)
                    if (st->cache.slot_of(pr.first, pr.second) < 0) ranked.push_back(pr);
        }
        if (multi_remote || std::any_of(o.expert_cache_remote_auto.begin(), o.expert_cache_remote_auto.end(),
                                        [](bool automatic) { return automatic; })) {

            std::vector<uint8_t> seen((size_t) g.n_layers * (size_t) g.n_expert, 0);
            for (const auto& pair : ranked)
                if (pair.first >= 0 && pair.first < g.n_layers && pair.second >= 0 && pair.second < g.n_expert)
                    seen[(size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second] = 1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                for (int64_t l = 0; l < g.n_layers; ++l)
                    if (!seen[(size_t) l * (size_t) g.n_expert + (size_t) e])
                        ranked.emplace_back((int32_t) l, (int32_t) e);
            std::fprintf(stderr, "hero generate: remote ranking: %zu profiled pairs, "
                                 "%zu other pairs to fill CUDA1..3\n", profile.size(), ranked.size() - profile.size());
        }
        std::array<std::vector<std::pair<int32_t, int32_t>>, 3> by_device;
        if (multi_remote) {

            std::vector<uint8_t> assigned((size_t) g.n_layers * (size_t) g.n_expert, 0);
            const int devices = 1 + (o.expert_cache_remote[1] > 0) + (o.expert_cache_remote[2] > 0);
            int next = 0;
            for (const auto& pair : ranked) {
                if (pair.first < 0 || pair.first >= g.n_layers || pair.second < 0 || pair.second >= g.n_expert ||
                    xcache.slot_of(pair.first, pair.second) >= 0) continue;
                const size_t index = (size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second;
                if (assigned[index]) continue;
                int target = -1;
                if (o.expert_cache_remote_placement == "layer") {
                    target = pair.first % devices;

                    if (by_device[(size_t) target].size() >=
                        (size_t) o.expert_cache_remote[(size_t) target]) continue;
                } else {
                    for (int i = 0; i < devices; ++i) {
                        const int r = (next + i) % devices;
                        if (by_device[(size_t) r].size() < (size_t) o.expert_cache_remote[(size_t) r]) {
                            target = r;
                            break;
                        }
                    }
                    if (target < 0) break;
                }
                assigned[index] = 1;
                by_device[(size_t) target].push_back(pair);
                next = (target + 1) % devices;
            }
            std::fprintf(stderr, "hero generate: remote ranks %s across %d CUDA devices\n",
                         o.expert_cache_remote_placement == "layer" ? "grouped by layer" : "striped", devices);
        } else {
            by_device[0] = std::move(ranked);
        }
        std::vector<uint8_t> claimed((size_t) g.n_layers * (size_t) g.n_expert, 0);
        for (auto& st : stages)
            for (const auto& pr : st->profile)
                if (st->cache.slot_of(pr.first, pr.second) >= 0)
                    claimed[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 1;
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
            if (remote_opt) remote_opt->attach(remote_experts[(size_t) r]);
            if (!remote_experts[(size_t) r].open(remote_dev[r], o.expert_cache_remote[(size_t) r],
                     g.n_layers, g.n_expert, by_device[(size_t) r], xcache, *srcp, claimed, err,
                     o.expert_cache_remote_auto[(size_t) r])) {
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "hero generate: CUDA%d: %lld additional experts, %.2f GiB; "
                                 "results return through pinned host rows\n", remote_dev[r],
                         (long long) remote_experts[(size_t) r].resident(), remote_experts[(size_t) r].gib());
        }
    }

    hero::core::PeerExperts peer;
    if (o.peer_device >= 1) {
        if (profile.empty() || srcp == nullptr || o.expert_cache <= 0) {
            std::fprintf(stderr, "hero generate: --peer-device needs --expert-profile and the expert cache\n");
            return 1;
        }
        const auto tp0 = Clock::now();
        if (!peer.open(o.peer_device, profile, xcache, *srcp, g.n_layers, g.n_expert, o.peer_reserve_mib, o.peer_slots,
                       err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: peer GPU %d: %lld experts, %.2f GiB (filled in %.1f s); with the primary's "
                             "%lld that is %lld of %lld on the GPUs\n", o.peer_device, (long long) peer.resident(), peer.gib(),
                     std::chrono::duration<double>(Clock::now() - tp0).count(), (long long) xcache.slots(),
                     (long long) (peer.resident() + xcache.slots()), (long long) (g.n_layers * g.n_expert));
    }

    if (remote_opt && !remote_opt->init(err)) { std::fprintf(stderr, "hero generate: %s\n", err.c_str()); return 1; }
    Drive drive;

    const bool disjoint_adapt = [] { const char* v = std::getenv("HERO_DISJOINT_ADAPT"); return v != nullptr && std::atoi(v) != 0; }();
    auto helper_holds = [&](int64_t l, int32_t e) -> bool {
        if (!disjoint_adapt) return false;
        for (int r = 0; r < drive.d.remote_count; ++r)
            if (drive.d.remote[r]->holds(l, e)) return true;
        return false;
    };
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        drive.d.remote[drive.d.remote_count++] = &remote_experts[(size_t) r];
    drive.d.peer = peer.valid() ? &peer : nullptr;
    drive.d.hit_cpu_order = o.expert_cache_cpu_order;
    drive.d.split_rows = !o.no_split_rows;
    drive.d.pool = &pool;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    drive.d.jobs.resize((size_t) K);

    hero::core::RouterLookahead lookahead;

    const bool fs_ahead = srcp != nullptr && [] { const char* v = std::getenv("HERO_FS_SLOTS"); return v != nullptr && std::atoi(v) > 0; }() &&
                          [] { const char* v = std::getenv("HERO_FS_AHEAD"); return v == nullptr || std::atoi(v) != 0; }();

    const bool la_stats = srcp != nullptr && [] { const char* v = std::getenv("HERO_LOOKAHEAD_STATS"); return v != nullptr && std::atoi(v) != 0; }();
    if (!timeline.lfu && srcp != nullptr && ((srcp == &src && src.warms()) || fs_ahead || la_stats) &&
        [] { const char* v = std::getenv("HERO_LOOKAHEAD"); return v == nullptr || std::atoi(v) != 0; }()) {
        std::vector<std::vector<uint16_t>> routers((size_t) g.n_layers);
        bool ok = true;
        for (int64_t l = 0; l < g.n_layers && ok; ++l) {
            const hero::core::WeightRef* w = wt.find("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
            ok = w != nullptr && w->kind == hero::core::WeightKind::Bf16InF32 &&
                 w->bytes == (uint64_t) (g.n_expert * g.n_embd) * 2;
            if (!ok) break;
            routers[(size_t) l].resize((size_t) (g.n_expert * g.n_embd));
            ok = cudaMemcpy(routers[(size_t) l].data(), w->data, (size_t) w->bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        const char* kv = std::getenv("HERO_LOOKAHEAD_K");
        if (ok && lookahead.start(std::move(routers), g.n_embd, g.n_expert, kv ? std::atoi(kv) : 10, srcp, err, fs_ahead || la_stats)) {
            drive.d.lookahead = &lookahead;
            if (la_stats) lookahead.enable_stats(g.n_layers);
            if (const char* dv = std::getenv("HERO_IO_PREFETCH_DEPTH"); dv != nullptr && std::atoi(dv) > 0)
                lookahead.set_depth(std::atoi(dv));
            else if (srcp == &src && src.io_prefetch())
                lookahead.set_depth(2);
            std::fprintf(stderr, "hero generate: routing-aware prefetch on (the next layer's router%s)\n",
                         fs_ahead ? ", feeding the Foresight swap space" : ", file tier");
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr, "hero generate: routing-aware prefetch off (%s)\n",
                         ok ? err.c_str() : "the routers are not BF16 in the arena");
            err.clear();
        }
    }

    void* hit_scratch = nullptr;
    int32_t* d_hit_slot = nullptr;
    int32_t* d_hit_dst = nullptr;
    uint8_t* d_hit_q8 = nullptr;
    float* d_hit_q8_scale = nullptr;
    float* d_hit_out = nullptr;
    if (o.expert_cache > 0 && !o.no_pool) {
        const uint64_t sb = hero::kernels::moe_hit_grouped_scratch_bytes(K, g.n_embd, hero::kernels::cpu::FF);
        if (cudaMalloc(&hit_scratch, (size_t) sb) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_slot, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_dst, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_q8, (size_t) (g.n_embd / 32) * 34) != cudaSuccess ||

            cudaMalloc((void**) &d_hit_q8_scale, (size_t) (g.n_embd / 32) * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_out, (size_t) K * g.n_embd * 4) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: the R4 hit path could not allocate its device buffers\n");
            return 1;
        }
        drive.d.cache = &xcache;
        drive.d.cache_stream = main_cs;
        drive.d.cache_base = (const uint8_t*) xcache.device_slot(0);
        drive.d.cache_blob = (int64_t) hero::kernels::cpu::expert_layout().max_blob;
        drive.d.cache_slot_off = xcache.slot_offsets();
        drive.d.hit_scratch = hit_scratch;
        drive.d.parts_out = d_parts;
        drive.d.hit_out = d_hit_out;
        drive.d.parts_elems = K * g.n_embd;
        drive.d.mixed = ss.block.mixed;
        drive.d.x_q8_0_hit = d_hit_q8;
        drive.d.x_q8_0_hit_scale = d_hit_q8_scale;
        drive.d.d_slot = d_hit_slot;
        drive.d.d_dst = d_hit_dst;
        drive.d.h_slot.resize((size_t) K);
        cudaEvent_t hit_done = nullptr;
        if (cudaEventCreate(&hit_done) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: the hit path could not create its probe event\n");
            return 1;
        }
        drive.d.hit_done = (void*) hit_done;
        drive.d.hit_poke = !o.no_hit_poke;
        drive.d.h_dst.resize((size_t) K);
        mem_mark("the R4 hit path");
        std::fprintf(stderr, "hero generate: R4 hit path ON - resident experts are computed on the GPU\n");
    }

    if (o.stage_timing) {
        if (!o.no_capture) {
            std::fprintf(stderr, "hero generate: --stage-timing records CUDA events inside the layer path, "
                                 "and an event record inside a stream capture is silently dropped. Pass "
                                 "--no-capture as well.\n");
            return 2;
        }
        if (!hero::core::stage_timing_enable()) {
            std::fprintf(stderr, "hero generate: stage_timing_enable failed\n");
            return 1;
        }
        hero::core::stage_timing_name(0, "gr_read (attn)");
        hero::core::stage_timing_name(1, "attention block");
        hero::core::stage_timing_name(2, "gr_write (attn)");
        hero::core::stage_timing_name(3, "gr_read (ffn)");
        hero::core::stage_timing_name(4, "moe_route");
        hero::core::stage_timing_name(5, "moe_finish");
        hero::core::stage_timing_name(6, "gr_write (ffn)");

        hero::core::stage_timing_name(8, "  gdn: quantize x");
        hero::core::stage_timing_name(9, "  gdn: qkv gemv");
        hero::core::stage_timing_name(10, "  gdn: conv+silu");
        hero::core::stage_timing_name(11, "  gdn: l2 norms");
        hero::core::stage_timing_name(12, "  gdn: alpha/beta/gate");
        hero::core::stage_timing_name(13, "  gdn: gdn_step");
        hero::core::stage_timing_name(14, "  gdn: z + out_norm");
        hero::core::stage_timing_name(15, "  gdn: out gemv");
    }
    std::FILE* routing = nullptr;
    if (!o.dump_routing.empty()) {
        if (o.no_pool) {
            std::fprintf(stderr, "hero generate: --dump-routing needs the expert pool; the routed ids reach "
                                 "the host through the doorbell the pool reads. Drop --no-pool.\n");
            return 2;
        }
        routing = std::fopen(o.dump_routing.c_str(), "wb");
        if (routing == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing;
    }
    hero::core::PoolFn pool_fn = o.no_pool ? nullptr : &drive_pool;

    hero::core::HitFn hit_fn =
        (o.no_pool || o.expert_cache <= 0) ? nullptr : &hero::core::expert_hit_run;
    void* pool_user = o.no_pool ? nullptr : (void*) &drive;
    std::fprintf(stderr, "hero generate: %d expert-pool workers%s%s\n", pool.workers(),
                 pool.host_works() ? " + the host thread" : "",
                 o.no_pool ? " (UNUSED: --no-pool)" : "");

    hero::core::SessionGraphs gr;
    if (!o.no_capture && !native_pack) {

        if (!hero::core::session_capture(wt, g, ss, d_parts, gr, err, o.gpu_stages, 0,
                                           multi_gpu ? split_at[0] : -1)) {
            std::fprintf(stderr, "hero generate: session_capture: %s\n", err.c_str());
            return 1;
        }
    }

    if (o.no_capture && !o.no_pool) {
        std::fprintf(stderr,
                     "hero generate: --no-capture runs `session_token`, which has NO CPU expert pool hook, so "
                     "the routed experts would silently contribute nothing. Pass --no-pool as well if the "
                     "GPU-only floor is what you want.\n");
        return 2;
    }

    if (o.no_capture && !o.dump_layers.empty()) {
        std::fprintf(stderr,
                     "hero generate: --dump-layers is written by `session_loop`; `--no-capture` runs "
                     "`session_token` instead, which never fills the staging buffer. Drop one of the two.\n");
        return 2;
    }
    if (o.no_capture && !o.dump_halves.empty()) {
        std::fprintf(stderr,
                     "hero generate: --dump-halves is CAPTURED into the layer graphs, so it needs the "
                     "captured path; `--no-capture` never records it. Drop one of the two.\n");
        return 2;
    }

    mem_mark("the expert cache and the graphs");
    std::fprintf(stderr, "hero generate: session is up (engine %s)\n", HERO_VERSION);
    auto run_head = [&](void* stream) -> bool {
        if (!native_head.loaded())
            return hero::core::lm_head(wt, g, ss.block, d_logits, stream, err);
        return hero::core::lm_head_mix(wt, g, ss.block, stream, err) &&
               native_head.run(ss.block.mixed, d_logits, stream, err);
    };
    float* d_emb = nullptr;
    if (cudaMalloc(&d_emb, (size_t) g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "hero generate: the embedding buffer failed\n");
        return 1;
    }

    int* d_next = nullptr;
    if (cudaMalloc(&d_next, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "hero generate: the sampler output buffer failed\n");
        return 1;
    }

    void* token_stream = o.stream_token ? main_cs : nullptr;
    auto put_input = [&](int64_t tok, int64_t pos) -> bool {
        if (!hero::core::embed_row(wt, g, tok, d_emb, token_stream, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return false;
        }
        if (pos == 0) {
            hero::core::session_zero(ss, g, d_emb, token_stream);
        } else {
            for (int64_t c = 0; c < g.hc; ++c)
                if (cudaMemcpyAsync(ss.R + (size_t) c * g.n_embd, d_emb, (size_t) g.n_embd * 4,
                                    cudaMemcpyDeviceToDevice, (cudaStream_t) token_stream) != cudaSuccess) {
                    std::fprintf(stderr, "hero generate: the residual broadcast failed\n");
                    return false;
                }
        }
        return o.stream_token || cudaDeviceSynchronize() == cudaSuccess;
    };

    hero::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;

    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            std::fprintf(stderr, "hero generate: sampling greedy\n");
        else
            std::fprintf(stderr, "hero generate: sampling temperature=%g top_k=%d top_p=%g seed=%llu\n",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }

    std::FILE* dump = nullptr;

    int32_t hdr[2] = {0, 0};
    bool hdr_written = false;
    const int64_t dump_positions = (int64_t) o.tokens.size() - 1 + o.max_new;
    if (!o.dump_logits.empty()) {
        if (dump_positions > INT32_MAX || n_vocab > INT32_MAX) {
            std::fprintf(stderr, "hero generate: logits dump dimensions exceed int32\n");
            return 2;
        }
        dump = std::fopen(o.dump_logits.c_str(), "wb");
        if (dump == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.dump_logits.c_str());
            return 1;
        }

        const int32_t n_rows = (int32_t) hero::program::logits_selection::row_count(dump_positions, o.logits_stride);
        hdr[0] = n_vocab; hdr[1] = n_rows;
    }

    std::FILE* layer_dump = nullptr;
    float* layer_stage = nullptr;
    const size_t layer_floats = (size_t) (g.n_layers + 1) * (size_t) g.hc * (size_t) g.n_embd;
    if (!o.dump_layers.empty()) {
        layer_dump = std::fopen(o.dump_layers.c_str(), "wb");
        if (layer_dump == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.dump_layers.c_str());
            return 1;
        }
        if (cudaHostAlloc((void**) &layer_stage, layer_floats * sizeof(float), cudaHostAllocDefault) !=
            cudaSuccess) {
            std::fprintf(stderr, "hero generate: cannot pin the layer-dump staging buffer\n");
            return 1;
        }
    }

    std::vector<int64_t> produced;
    double total_ms = 0;
    double prefill_ms = 0;
    const Clock::time_point t_start = Clock::now();
    double ttft_ms = 0;
    const int64_t n_prompt = (int64_t) o.tokens.size();
    int64_t tok = o.tokens[0];

    if (o.gpu_stages) {
        hero::core::doorbell_reset(db);
        double mix = 0, ffn = 0, post = 0;
        if (!hero::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {

            std::fprintf(stderr, "hero generate: %s%s\n", err.c_str(),
                         native_pack ? " - a native (IQ) pack has no per-layer graphs to replay. Its decode window's GPU "
                                       "stages are printed per request by the serve path instead: HERO_VERIFY_PROFILE=1 "
                                       "HERO_DECODE_TIMING=1 with --serve (docs/DETAILS.md, \"Where a decode window's "
                                       "time goes\")" : "");
            return 1;
        }
        const int reps = 20;
        double t_mix = 0, t_ffn = 0, t_post = 0;
        for (int r = 0; r < reps; ++r) {
            if (!hero::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
            t_mix += mix;
            t_ffn += ffn;
            t_post += post;
        }
        const double tot = t_mix + t_ffn + t_post;
        std::printf("\nper-stage GPU time on the CAPTURED graph, one token over %lld layers\n",
                    (long long) g.n_layers);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "mixer (gr_read+attn+gr_write)",
                    t_mix / reps, t_mix / reps / (double) g.n_layers, 100.0 * t_mix / tot);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "ffn front + router",
                    t_ffn / reps, t_ffn / reps / (double) g.n_layers, 100.0 * t_ffn / tot);
        std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "post (moe_finish+gr_write)",
                    t_post / reps, t_post / reps / (double) g.n_layers, 100.0 * t_post / tot);
        std::printf("  %-22s %9.3f ms/token\n", "sum of the three", tot / reps);

        {

            std::vector<double> acc((size_t) g.n_layers, 0.0), per;
            double f2 = 0, p2 = 0;
            for (int r = 0; r < reps; ++r) {
                if (!hero::core::session_replay_stages_per_layer(g, 0, 0, ss, gr, main_cs, per, f2, p2, err)) {
                    std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                    return 1;
                }
                for (int64_t l = 0; l < g.n_layers; ++l) acc[(size_t) l] += per[(size_t) l];
            }
            double gdn = 0, qsa = 0, worst = 0;
            int64_t ng = 0, nq = 0, worst_l = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const double v = acc[(size_t) l] / reps;
                if (hero::core::is_qsa_layer(g, l)) { qsa += v; ++nq; }
                else { gdn += v; ++ng; }
                if (v > worst) { worst = v; worst_l = l; }
            }
            std::printf("\n  the mixer by layer kind, averaged over %d runs\n", reps);
            std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "GDN layers",
                        gdn, ng ? gdn / (double) ng : 0.0, (long long) ng);
            std::printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "QSA layers",
                        qsa, nq ? qsa / (double) nq : 0.0, (long long) nq);
            std::printf("  %-22s layer %lld at %.3f ms\n", "worst mixer layer", (long long) worst_l, worst);
            std::printf("  %-22s %9.3f ms/token (must equal the mixer above)\n", "GDN + QSA", gdn + qsa);
        }

        {
            std::vector<double> acc5(5, 0.0), per, s5;
            for (int r = 0; r < reps; ++r) {
                if (!hero::core::session_replay_stage_prefixes(g, 0, 0, ss, gr, main_cs, s5, per, err)) {
                    std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                    return 1;
                }
                for (int k = 0; k < 5; ++k) acc5[(size_t) k] += s5[(size_t) k];
            }
            static const char* sn[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                        "3 gr_read (ffn)", "4 moe_route (router)"};
            const char* kind[5] = {"GR", "ATTN", "GR", "GR", "ROUTER"};
            double tot5 = 0, gr_ms = 0;
            std::printf("\n  the five stages separately, by differencing prefixes\n");
            std::printf("  %-24s %-8s %10s %10s %8s\n", "stage", "kind", "ms/token", "ms/layer", "share");
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                tot5 += v;
                if (k != 1 && k != 4) gr_ms += v;
                std::printf("  %-24s %-8s %10.3f %10.4f %7.1f%%\n", sn[k], kind[k], v,
                            v / (double) g.n_layers, 0.0);
            }
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                (void) v;
            }
            std::printf("  %-24s %-8s %10.3f\n", "sum of the five", "", tot5);
            std::printf("  %-24s %-8s %10.3f   <- R3.3's target is <= 3 ms for all four passes\n",
                        "GR passes (0,2,3)", "GR", gr_ms);
            std::printf("\n  the three-graph total above was %.3f ms/token; the five must account for it.\n",
                        tot / reps);

            {
                double sweep[6] = {0, 0, 0, 0, 0, 0};
                for (int k = 1; k <= 5; ++k) {
                    double acc = 0, one = 0;
                    for (int r = 0; r < reps; ++r) {
                        if (!hero::core::session_replay_stage_sweep(g, 0, 0, ss, gr, main_cs, k, one, err)) {
                            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                            return 1;
                        }
                        acc += one;
                    }
                    sweep[k] = acc / reps;
                }
                std::printf("\n  the same five stages, by SWEEPING each prefix back to back (no graph switching)\n");
                std::printf("  %-24s %10s %10s %12s\n", "stage", "prefix sweep", "difference", "bias");
                static const char* sn2[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                             "3 gr_read (ffn)", "4 moe_route (router)"};
                for (int k = 0; k < 5; ++k) {
                    const double sw = sweep[k + 1] - sweep[k];
                    const double df = acc5[(size_t) k] / reps;
                    std::printf("  %-24s %10.3f %10.3f %11.1f%%\n", sn2[k], sw, df,
                                sw != 0.0 ? 100.0 * (df / sw - 1.0) : 0.0);
                }
                std::printf("  %-24s %10.3f   (full pre, 48 layers)\n", "prefix 5 total", sweep[5]);
            }
        }
        std::printf("\n  compare `--gpu-only-full`, which replays the same work as TWO graphs per layer.  The\n");
        std::printf("  three sum slightly above it because each launch carries the driver's gap.\n");
        hero::core::session_graphs_free(gr);
        hero::core::doorbell_free(db);
        cudaFree(d_next);
        return 0;
    }

    if (o.graph_only) {
        hero::core::doorbell_reset(db);

        if (!hero::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
            std::fprintf(stderr, "hero generate: session_replay warm: %s\n", err.c_str());
            return 1;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero generate: session_replay warm faulted\n");
            return 1;
        }
        const int reps = 20;
        const Clock::time_point t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            if (!hero::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "hero generate: session_replay: %s\n", err.c_str());
                return 1;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero generate: session_replay faulted: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / (double) reps;
        std::printf("pre graphs only   %8.2f ms per token over %lld layers  ->  %.2f tok/s of GPU work\n", ms,
                    (long long) g.n_layers, ms > 0 ? 1000.0 / ms : 0.0);
        std::printf("                  %8.3f ms per layer\n", ms / (double) g.n_layers);
        return 0;
    }

    if (o.gpu_only_full) {
        hero::core::doorbell_reset(db);
        const int reps = 20;
        double ms_layers = 0, ms_head = 0;
        for (int r = -1; r < reps; ++r) {
            const Clock::time_point t0 = Clock::now();
            if (!hero::core::session_replay_full(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "hero generate: session_replay_full: %s\n", err.c_str());
                return 1;
            }

            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "hero generate: gpu-only-full layers faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t1 = Clock::now();
            if (!run_head(main_cs)) {
                std::fprintf(stderr, "hero generate: gpu-only-full lm_head: %s\n", err.c_str());
                return 1;
            }
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "hero generate: gpu-only-full head faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t2 = Clock::now();
            if (r < 0) continue;
            ms_layers += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ms_head += std::chrono::duration<double, std::milli>(t2 - t1).count();
        }
        ms_layers /= (double) reps;
        ms_head /= (double) reps;
        const double ms = ms_layers + ms_head;
        std::printf("GPU floor pre+post+head %7.2f ms per token  ->  %.2f tok/s of GPU work\n", ms,
                    ms > 0 ? 1000.0 / ms : 0.0);
        std::printf("                  %8.3f ms layers (%lld x pre+post)\n", ms_layers, (long long) g.n_layers);
        std::printf("                  %8.3f ms per layer\n", ms_layers / (double) g.n_layers);
        std::printf("                  %8.3f ms LM head\n", ms_head);
        return 0;
    }

    hero::core::SessionLoopScratch loop_scratch;
    struct ScratchFree {
        hero::core::SessionLoopScratch* p;
        ~ScratchFree() { if (p != nullptr) p->free(); }
    } scratch_free{&loop_scratch};

    if (!loop_scratch.init((size_t) K * g.n_embd * 4, err)) {
        std::fprintf(stderr, "hero generate: %s\n", err.c_str());
        return 1;
    }

    hero::core::TokenGraph tgraph;
    struct TokenGraphFree {
        hero::core::TokenGraph* p;
        ~TokenGraphFree() { hero::core::token_graph_free(*p); }
    } tgraph_free{&tgraph};

    std::vector<int32_t> host_res;

    auto res_put = [&host_res](int32_t* dst) -> cudaError_t {
        const cudaError_t e = cudaMemcpy(dst, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
    };
    int32_t* d_res = nullptr;
    int32_t* d_hit_count = nullptr;
    hero::core::TokenHits thits;
    const bool graph_hits = hit_fn != nullptr && !profile.empty() && !o.no_pool;
    if (graph_hits && !o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), hero::core::kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int st = multi_gpu ? stage_of(l) : 0;
                const int32_t slot = st > 0 ? stages[(size_t) st - 1]->cache.slot_of(l, e) : xcache.slot_of(l, e);
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != hero::core::kNotResident) ++resident;
            }
        if (cudaMalloc((void**) &d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &d_hit_count, sizeof(int32_t)) != cudaSuccess ||
            res_put(d_res) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;

        {
            static const bool keep = std::getenv("HERO_ARENA_RELEASE") && std::getenv("HERO_ARENA_RELEASE")[0] == '0';
            rss_probe("before the release");
            uint64_t released = 0;
            if (!keep)
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] != hero::core::kNotResident)
                        released += srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            if (released > 0)
                std::fprintf(stderr, "hero generate: expert arena: %.2f GiB of VRAM-held experts handed back to the OS\n",
                             (double) released / (1024.0 * 1024.0 * 1024.0));
            rss_probe("after the release");
            int64_t pf = 0;
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] == hero::core::kNotResident) {
                    srcp->prefetch((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
                    ++pf;
                }
            (void) pf;
            rss_probe("after the prefetch hints");
        }
        for (auto& st : stages) {
            const hero::core::OnDevice on(st->dev);
            if (cudaMalloc((void**) &st->d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
                res_put(st->d_res) !=
                    cudaSuccess) {
                std::fprintf(stderr, "hero generate: layer split: CUDA%d residency table failed\n", st->dev);
                return 1;
            }
        }
        thits.cache_base = drive.d.cache_base;
        thits.blob = drive.d.cache_blob;
        thits.d_slot = drive.d.d_slot;
        thits.d_dst = drive.d.d_dst;
        thits.d_count = d_hit_count;
        thits.x_q8 = drive.d.x_q8_0_hit;
        thits.x_scale = drive.d.x_q8_0_hit_scale;
        thits.scratch = drive.d.hit_scratch;
        thits.hit_out = drive.d.hit_out;
        drive.d.host_res = host_res.data();
        std::fprintf(stderr, "hero generate: token graph hit path: %lld resident experts, decided on the device\n",
                     (long long) resident);
    }
    if (!o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr &&
        (hit_fn == nullptr || thits.on()) && !native_pack && !multi_gpu) {
        if (!hero::core::session_capture_token(wt, g, ss, d_parts, loop_scratch.y_miss, loop_scratch.parts_bytes,
                                                 tgraph, err, thits.on() ? &thits : nullptr)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: token graph captured (48 layers, one launch per token)\n");
    }

    double ms_ple = 0, ms_embed = 0, ms_layers = 0, ms_head = 0, ms_readback = 0, ms_sample = 0;
    int64_t phase_tokens = 0;

    if (srcp != nullptr && o.prefill_chunk > 0) {
        uint64_t pinned = 0, total = 0;
        const auto& lay = hero::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_bytes(l);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        double share = total ? (double) pinned / (double) total : 1.0;
        if (const char* t = std::getenv("HERO_TEST_PINNED_SHARE")) share = std::atof(t);
        hero::prefill::Prefill::set_pinned_share(share);
    }

    auto slots_from_bytes = [&](uint64_t need) -> int64_t {
        const int64_t blob = (int64_t) hero::kernels::cpu::expert_layout().max_blob;
        int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
        if (xcache.slot_offsets() != nullptr) {
            k = 0;
            while (k < xcache.slots() &&
                   (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k]) < need) ++k;
        }
        return k;
    };

    auto bytes_from_slots = [&](int64_t k) -> uint64_t {
        if (k <= 0) return 0;
        if (xcache.slot_offsets() != nullptr)
            return (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[xcache.slots() - k]);
        return (uint64_t) k * (uint64_t) hero::kernels::cpu::expert_layout().max_blob;
    };
    auto lend_slots = [&](int64_t c) -> int64_t {
        return slots_from_bytes(hero::prefill::Prefill::bytes_needed(g, ss, c, srcp != nullptr));
    };

    auto request_chunk = [](int64_t tokens, int64_t max_chunk) -> int64_t {
        if (tokens <= 0 || max_chunk <= 0) return 0;
        const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                    ? tokens
                                    : ((tokens + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };

    static const bool equal_chunks = [] { const char* e = std::getenv("HERO_PREFILL_EQUAL"); return e != nullptr && e[0] == '1'; }();
    auto equal_chunk = [&](int64_t tokens, int64_t max_chunk) -> int64_t {
        const int64_t plain = request_chunk(tokens, max_chunk);
        if (!equal_chunks || tokens <= 0 || max_chunk <= 0) return plain;
        const int64_t n = tokens / max_chunk + (tokens % max_chunk != 0);
        const int64_t last = tokens - (n - 1) * max_chunk;
        if (n <= 1 || last < hero::prefill::Prefill::stream_all_min_tokens()) return plain;
        const int64_t per = tokens / n + (tokens % n != 0);
        const int64_t rounded = per > std::numeric_limits<int64_t>::max() - 255 ? per : ((per + 255) / 256) * 256;
        return std::min(max_chunk, rounded);
    };

    auto planned_chunk = [&](int64_t tokens, int64_t cap, int64_t plan) -> int64_t {
        if (plan <= 0 || plan >= cap || tokens <= 0) return equal_chunk(tokens, cap);
        return hero::program::prefill_plan::balanced_chunk(tokens, cap, plan);
    };

    const int64_t kAutoLendPct = [] {
        const char* v = std::getenv("HERO_PREFILL_LEND_PCT");
        return v ? (int64_t) std::atoi(v)
                 : (int64_t) (hero::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
    }();

    int64_t auto_ceiling = std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));

    if (multi_gpu && o.prefill_gfx12_16k) {
        static const char* keep16 = std::getenv("HERO_SPLIT_CHUNK16K");
        if (!(keep16 != nullptr && std::atoi(keep16) != 0)) {
            auto_ceiling = std::min<int64_t>(auto_ceiling, 8192);
            o.prefill_auto_max = std::min<int64_t>(o.prefill_auto_max, 8192);
            o.prefill_chunk = std::min<int64_t>(o.prefill_chunk, 8192);
        }
    }

    if (o.prefill_gfx12_16k && auto_ceiling > 8192) {
        static const char* force16 = std::getenv("HERO_GFX12_CHUNK");
        const int64_t extra_slots = std::max<int64_t>(0, lend_slots(16384) - lend_slots(8192));
        const uint64_t extra_mib = ((uint64_t) extra_slots * hero::kernels::cpu::expert_layout().max_blob) >> 20;
        const auto hm = hero::core::sample_host_memory();
        const uint64_t avail_mib = hm ? hm->available >> 20 : mem_sample().avail_mib;

        uint64_t pin_mib = 0;
        if (o.resident_cpu_experts) {
            const uint64_t total = hero::kernels::cpu::expert_layout().total;
            const uint64_t cached = (uint64_t) std::max<int64_t>(0, (int64_t) xcache.bytes());
            pin_mib = ((total > cached ? total - cached : 0) +
                       (uint64_t) std::max<int64_t>(0, lend_slots(8192)) * hero::kernels::cpu::expert_layout().max_blob) >> 20;
        }
        if (avail_mib > 0 && avail_mib < pin_mib + extra_mib + 6144 && !(force16 != nullptr && force16[0] == '1')) {
            auto_ceiling = std::min<int64_t>(auto_ceiling, 8192);
            o.prefill_auto_max = std::min<int64_t>(o.prefill_auto_max, 8192);
            o.prefill_chunk = std::min<int64_t>(o.prefill_chunk, 8192);
            std::fprintf(stderr, "hero generate: gfx12: prompt chunks stay at 8192: 16384 would lend %lld more cache slots "
                                 "(%llu MiB more held in RAM during a prompt), and %llu MiB of RAM is available for %llu MiB "
                                 "of resident experts plus that (#2090; HERO_GFX12_CHUNK=1 takes 16384 anyway)\n",
                         (long long) extra_slots, (unsigned long long) extra_mib, (unsigned long long) avail_mib,
                         (unsigned long long) pin_mib);
        }
    }
    if (o.prefill_auto_cap > 0) auto_ceiling = std::min<int64_t>(auto_ceiling, o.prefill_auto_cap);

    auto biggest_chunk = [](int64_t ceiling, auto&& ok) -> int64_t {
        if (ceiling < 256) return 0;
        int64_t lo = 1, hi = ceiling / 256, best = 0;
        while (lo <= hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
        }
        return best;
    };
    auto plan_lend = [&](int64_t& chunk) -> int64_t {
        auto slots_for = lend_slots;

        auto old_rule = [&]() -> int64_t {
            hero::prefill::Prefill::set_ring_budget(0, 0);
            static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
            for (const int64_t c : kAutoChunks) {

                if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) continue;
                if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) continue;
                const int64_t k = slots_for(c);
                if (k + 128 <= xcache.slots() && k * 100 <= kAutoLendPct * xcache.slots()) return c;
            }
            return 0;
        };
        if (o.prefill_auto && !hero::prefill::Prefill::ring_bytes_enabled()) {
            const int64_t c = old_rule();
            if (c > 0) { chunk = c; return slots_for(c); }
            return 0;
        }
        if (o.prefill_auto) {

            constexpr int64_t kRingMin = 16;
            const int64_t small = old_rule();
            const int64_t ring_max = hero::prefill::Prefill::ring_cap_for(small);
            const int64_t budget = std::min(xcache.slots() - 128, kAutoLendPct * xcache.slots() / 100);

            const int64_t blob = (int64_t) hero::kernels::cpu::expert_layout().max_blob;
            const uint64_t avail = bytes_from_slots(budget);
            auto room_of = [&](int64_t t) -> int64_t {
                const uint64_t nonring = hero::prefill::Prefill::bytes_needed_no_ring(g, ss, t, srcp != nullptr);
                return std::min((int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) blob), ring_max);
            };

            auto scan = [&](int64_t floor) -> int64_t {
                return biggest_chunk(auto_ceiling, [&](int64_t t) -> bool {
                    const int64_t room = room_of(t);
                    if (room < floor) return false;
                    hero::prefill::Prefill::set_ring_budget((int) room, 0);

                    const int64_t k = slots_for(t);
                    return k + 128 <= xcache.slots() && k * 100 <= kAutoLendPct * xcache.slots();
                });
            };
            int64_t c = scan(ring_max);
            if (c == 0 && ring_max < hero::prefill::Prefill::ring_default_slots()) c = scan(kRingMin);

            if (small >= c) {
                hero::prefill::Prefill::set_ring_budget(0, 0);
                if (small > 0) { chunk = small; return slots_for(small); }
                return 0;
            }
            hero::prefill::Prefill::set_ring_budget((int) room_of(c), small);
            chunk = c;
            return slots_for(c);
        }
        for (int64_t c = chunk; c >= 256; c /= 2) {
            const int64_t k = slots_for(c);
            if (k + 128 <= xcache.slots()) { chunk = c; return k; }
        }
        return 0;
    };

    auto host_plan_chunk = [&](int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                               const std::function<bool(int64_t)>& fits_vram,
                               const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                               const std::function<int64_t(int64_t)>& ring_full,
                               const std::function<void()>& restore, int64_t tokens_hint = 0) -> int64_t {
        namespace pp = hero::program::prefill_plan;
        const char* off = std::getenv("HERO_PREFILL_HOST_PLAN");
        if (!o.prefill_auto || chunk <= 0 || srcp != &src || (off != nullptr && off[0] == '0') ||
            !hero::prefill::Prefill::ring_bytes_enabled())
            return chunk;
        const auto& lay = hero::kernels::cpu::expert_layout();
        uint64_t total = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) total += (uint64_t) lay.blob_bytes(l) * (uint64_t) g.n_expert;
        if (total == 0 || gpu_cache_bytes >= total) return chunk;
        const auto hm = hero::core::sample_host_memory();
        if (!hm) return chunk;
        const uint64_t slack = 1200ull << 20;
        pp::Host host;
        host.page_cache = src.unbuffered() ? 0 : (hm->available > slack ? hm->available - slack : 0);
        host.h2d_gbps = g_last_h2d_gbps > 0.0 ? g_last_h2d_gbps : 12.0;
        std::string why;
        host.ssd_gbps = drive_read_gbps(o.native_preset.empty() ? o.pack : o.native_preset, why);
        if (const char* e = std::getenv("HERO_PREFILL_PLAN_TOKS"); e != nullptr && std::atof(e) > 0.0)
            host.compute_tok_s = std::atof(e);
        const uint64_t ram_copy = src.complement_ready() ? src.resident_bytes() : 0;
        const int64_t kept_slots = src.complement_ready() ? src.resident_lent_slots() : 0;
        const uint64_t slot_avg = cache_slots > 0 ? gpu_cache_bytes / (uint64_t) cache_slots : 0;
        const uint64_t kept_bytes = (uint64_t) std::max<int64_t>(0, kept_slots) * slot_avg;
        pp::Tier tier;
        tier.experts_total = total;
        tier.gpu_cache = gpu_cache_bytes;
        const uint64_t ram_outside_gpu = ram_copy > kept_bytes ? ram_copy - kept_bytes : 0;
        tier.file_tier = total > gpu_cache_bytes + ram_outside_gpu ? total - gpu_cache_bytes - ram_outside_gpu : 0;
        tier.extra_file = o.ple_gguf.empty() ? 0 : (350ull << 20);
        const int64_t tokens = tokens_hint > 0 ? tokens_hint
                                               : std::max<int64_t>(chunk, std::min<int64_t>(std::max<int64_t>(o.max_context, 4096), 32768));
        std::vector<pp::Option> opts;
        auto add = [&](int64_t c, int64_t ring_req) {
            hero::prefill::Prefill::set_ring_budget((int) ring_req, 0);
            if (!fits_vram(c)) return;
            pp::Option op;
            op.chunk = c;
            op.ring = hero::prefill::Prefill::ring_slots_for(c);
            op.ring_full = ring_full(c);
            uint64_t lb = 0;
            int64_t ls = 0;
            lend_of(c, lb, ls);
            op.lend_bytes = lb;
            op.lend_kept = std::min<uint64_t>(lb, kept_bytes);
            for (const pp::Option& e : opts) if (e.chunk == op.chunk && e.ring == op.ring) return;
            opts.push_back(op);
        };

        restore();
        pp::Option base;
        base.chunk = chunk;
        base.ring = hero::prefill::Prefill::ring_slots_for(chunk);
        base.ring_full = ring_full(chunk);
        {
            uint64_t lb = 0;
            int64_t ls = 0;
            lend_of(chunk, lb, ls);
            base.lend_bytes = lb;
            base.lend_kept = std::min<uint64_t>(lb, kept_bytes);
        }
        opts.push_back(base);
        for (int64_t c = chunk; c >= 512; c -= 256) {
            const int64_t full = ring_full(c);
            add(c, (int) full);
            if (full > 32) add(c, (int) (full / 2));
            if (full > 16) add(c, 16);
        }
        pp::Pick pick = pp::choose(host, tier, tokens, opts, 0);
        std::fprintf(stderr, "%s\n", pp::describe(pick, host, tokens).c_str());
        std::fprintf(stderr, "hero: prefill plan inputs: %.1f GiB experts, %.1f GiB in the GPU caches, %.1f GiB RAM copy "
                             "(%lld lend slots kept), file tier %.1f GiB; %.1f GiB available for the page cache%s; PCIe %.1f GB/s; "
                             "drive %.2f GB/s (%s); a %lld-token prompt\n",
                     (double) total / pp::kGiB, (double) gpu_cache_bytes / pp::kGiB, (double) ram_copy / pp::kGiB,
                     (long long) kept_slots, (double) tier.file_tier / pp::kGiB, (double) host.page_cache / pp::kGiB,
                     src.unbuffered() ? " (the file tier reads unbuffered: none)" : "", host.h2d_gbps, host.ssd_gbps, why.c_str(),
                     (long long) tokens);
        if (!pick.changed) {
            restore();
            return chunk;
        }
        hero::prefill::Prefill::set_ring_budget((int) pick.best.opt.ring, 0);
        return pick.best.opt.chunk;
    };

    struct KvGrow {
        bool on = false;
        int64_t top = 0, lo = 0;
        int64_t floor = 128;
        int64_t step = 8192;
        int64_t cells = 0;
        std::vector<hero::core::VmmChunk> spare;
        int64_t grows = 0, trims = 0, fresh = 0, evicted = 0, refilled = 0;
    } kvg;
    auto kvg_start = [&](int64_t top) {
        kvg.on = hero::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && d_res != nullptr &&
                 !host_res.empty() && srcp != nullptr && top > kvg.floor;
        if (!kvg.on) return;
        kvg.top = kvg.lo = top;
        kvg.cells = hero::core::qsa_kv_elastic_cells();
        if (const char* v = std::getenv("HERO_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) kvg.step = std::atoll(v);

        if (const char* v = std::getenv("HERO_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0) kvg.floor = std::atoll(v);
        std::fprintf(stderr, "hero generate: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                             "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                     (long long) kvg.cells, (long long) o.max_context,
                     (double) hero::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (double) hero::core::qsa_kv_elastic_full_bytes() / 1073741824.0, (long long) xcache.slots(),
                     (long long) top);
    };

    auto kvg_ensure = [&](int64_t cells, const std::function<void()>& quiesce) -> bool {
        if (!kvg.on || cells <= kvg.cells) return true;
        const int64_t target = std::min<int64_t>(o.max_context, (cells + kvg.step - 1) / kvg.step * kvg.step);
        const int64_t need = hero::core::qsa_kv_elastic_need(target);
        if (need == 0) { kvg.cells = hero::core::qsa_kv_elastic_cells(); return true; }
        quiesce();
        hero::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = hero::core::vmm_granularity();
        std::vector<int32_t> owner;

        std::vector<int32_t> rank;
        std::vector<std::pair<float, int32_t>> cold;
        auto heat = [&](int32_t i) -> float {
            const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i];
            return u * 1048576.0f - (float) rank[(size_t) i];
        };
        const auto& lay = hero::kernels::cpu::expert_layout();
        int64_t gave = 0, moved = 0;
        auto freeable = [&]() -> int64_t {
            const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
            int64_t k = 0;
            for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
            return k;
        };
        while ((int64_t) kvg.spare.size() + freeable() < need && kvg.lo > kvg.floor) {
            if (owner.empty()) {
                owner.assign((size_t) xcache.slots(), -1);
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
                rank.assign(host_res.size(), (int32_t) profile.size());
                for (size_t r = 0; r < profile.size(); ++r)
                    rank[(size_t) profile[r].first * (size_t) g.n_expert + (size_t) profile[r].second] = (int32_t) r;
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= kvg.top) cold.emplace_back(heat((int32_t) i), (int32_t) i);
                std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            }
            --kvg.lo;
            ++gave;
            if (const int32_t oi = owner[(size_t) kvg.lo]; oi >= 0) {
                const int64_t layer = oi / g.n_expert;
                int32_t vi = -1;
                if (!cold.empty() && cold.back().first < heat(oi)) {
                    vi = cold.back().second;
                    const int32_t vs = host_res[(size_t) vi];
                    nib::guard_raw(layer, "the elastic K/V's slot move (kvg_ensure)");
                    if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) < lay.blob_bytes(layer) ||
                        cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) kvg.lo),
                                   (size_t) lay.blob_bytes(layer), cudaMemcpyDeviceToDevice) != cudaSuccess)
                        vi = -1;
                    else {
                        cold.pop_back();
                        host_res[(size_t) oi] = vs;
                        host_res[(size_t) vi] = hero::core::kNotResident;
                        ++moved;
                    }
                }
                if (vi < 0) host_res[(size_t) oi] = hero::core::kNotResident;
                ++kvg.evicted;
            }
        }

        if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero: moving experts for the K/V failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        {
            const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
            for (int64_t c = c0; c < c1; ++c)
                if (r.mapped(c))
                    if (const hero::core::VmmChunk h = r.unmap(c)) kvg.spare.push_back(h);
        }
        if (gave > 0 &&
            cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "hero: the residency table upload failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        int64_t fresh = 0;
        auto grow_take = [&]() -> hero::core::VmmChunk {
            if (kvg.spare.empty()) { ++fresh; return 0; }
            const hero::core::VmmChunk h = kvg.spare.back();
            kvg.spare.pop_back();
            return h;
        };
        bool ok = hero::core::qsa_kv_elastic_grow(target, grow_take);

        if (!ok && hero::core::conversation_park_vram_release_all() > 0) {
            (void) cudaGetLastError();
            ok = hero::core::qsa_kv_elastic_grow(target, grow_take);
        }
        kvg.fresh += fresh;
        kvg.cells = hero::core::qsa_kv_elastic_cells();
        ++kvg.grows;
        std::fprintf(stderr, "hero: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                             "%lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                     (long long) kvg.cells, (double) hero::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                     (long long) xcache.slots(),
                     fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
        if (!ok)
            std::fprintf(stderr, "hero: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                         cudaGetErrorString(cudaGetLastError()));
        return ok;
    };

    auto kvg_trim = [&](int64_t cells, int64_t hold) -> bool {
        if (!kvg.on) return true;

        const int64_t want = std::max<int64_t>(cells, hold);
        const int64_t target = std::max<int64_t>(kvg.step, (want + kvg.step - 1) / kvg.step * kvg.step);
        if (kvg.cells < target + 2 * kvg.step || kvg.lo >= kvg.top) return true;
        hero::core::qsa_kv_elastic_shrink(target, [&](hero::core::VmmChunk h) { kvg.spare.push_back(h); });
        kvg.cells = hero::core::qsa_kv_elastic_cells();
        hero::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = hero::core::vmm_granularity();
        const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
        {
            const int64_t c0 = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            int64_t cend = c0, need = (int64_t) kvg.spare.size();
            while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
            if (!r.map_range(c0, cend, [&]() -> hero::core::VmmChunk {
                    if (kvg.spare.empty()) return 0;
                    const hero::core::VmmChunk h = kvg.spare.back();
                    kvg.spare.pop_back();
                    return h;
                }))
                std::fprintf(stderr, "hero: the expert cache could not take its VRAM back from the K/V\n");
        }
        const int64_t lo0 = kvg.lo;
        while (kvg.lo < kvg.top) {
            const int64_t a = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            const int64_t b = (int64_t) ((xcache.slot_offset(kvg.lo + 1) + G - 1) / G);
            bool all = true;
            for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
            if (!all) break;
            ++kvg.lo;
        }

        const auto& lay = hero::kernels::cpu::expert_layout();
        std::vector<std::pair<size_t, int32_t>> filled;
        size_t pi = 0;
        for (int64_t s = lo0; s < kvg.lo; ++s) {
            const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
            for (; pi < profile.size(); ++pi) {
                const int32_t l = profile[pi].first, e = profile[pi].second;
                const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) e;
                if (host_res[i] >= 0 || lay.blob_bytes(l) > room) continue;
                const uint8_t* b = srcp->blob_stable(l, e);
                if (b == nullptr) continue;
                nib::guard_raw(l, "the elastic K/V's refill (kvg_trim)");
                cudaMemcpyAsync(xcache.device_slot((int32_t) s), b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice,
                                nullptr);
                filled.emplace_back(i, (int32_t) s);
                ++pi;
                break;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero: refilling the expert cache failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        for (const auto& [i, s] : filled) host_res[i] = s;
        kvg.refilled += (int64_t) filled.size();

        if (res_put(d_res) != cudaSuccess) return false;
        for (const hero::core::VmmChunk h : kvg.spare) hero::core::vmm_chunk_free(h);
        kvg.spare.clear();
        ++kvg.trims;
        std::fprintf(stderr, "hero: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled from "
                             "the profile\n", (long long) kvg.cells, (long long) (kvg.lo - lo0));
        return true;
    };

    auto adapt_async_off = [&](const char* why) {
        std::fprintf(stderr, "hero generate: --adapt-async 1 is off (%s): the blocking adaptive tier\n", why);
        o.adapt_async = 0;
    };

    if (o.adapt_async_given < 0) {
        hero::core::AdaptAsyncAuto aa;
        aa.flag = o.adapt_async_given;
        aa.env = hero::core::adapt_async_env();
#if !defined(HERO_USE_HIP)
        aa.cuda = true;
#endif
        aa.serve = o.serve;
        aa.adaptive = o.adapt_every > 0 && o.adapt_swaps > 0;
        aa.arena = srcp == &arena_src;
        aa.multi_gpu = multi_gpu;
        aa.pipeline_windows = o.pipeline_windows >= 2;
        aa.batch = o.batch > 0;
        aa.peer = peer.valid();
        aa.remote_opt = remote_opt != nullptr;
        aa.adapt_overlap = adapt_overlap();
        o.adapt_async_self = hero::core::adapt_async_self_decides(aa);
    }
    if (o.adapt_async) {
        static const bool pl_async = [] {
            const char* v = std::getenv("HERO_PIPELINE_ADAPT_ASYNC");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const char* why = !o.serve ? "it needs --serve"
                        : o.adapt_every <= 0 || o.adapt_swaps <= 0 ? "the adaptive tier is off"
                        : !o.resident_cpu_experts && srcp != &arena_src ? "it needs the resident RAM mode, --resident-experts, or the expert arena"
                        : multi_gpu && srcp == &arena_src ? "not with a layer split in the arena mode"
                        : o.pipeline_windows >= 2 && srcp == &arena_src ? "not with --pipeline-windows 2 in the arena mode"
                        : o.batch > 0 && o.batch_groups > 1 ? "not with --batch-groups (the pipelined slot groups)"
                        : peer.valid() ? "not with --peer-device"
                        : remote_opt ? "not with --remote-expert-opt"
                        : o.pipeline_windows >= 2 && !pl_async ? "not with --pipeline-windows 2 (HERO_PIPELINE_ADAPT_ASYNC=0)"
                        : nullptr;
        if (why != nullptr) adapt_async_off(why);
    }

    if (o.serve && o.batch > 0 && o.batch_groups > 1 && multi_gpu) {
        const int every = hero::program::batch_groups::pipe_adapt_every(std::getenv("HERO_PIPE_ADAPT_EVERY"));
        if (every > 0)
            std::fprintf(stderr, "hero batch: HERO_PIPE_ADAPT_EVERY=%d: the pipelined groups run an adaptive-tier round "
                                 "every %d group windows (the pipeline empties for it)%s\n", every, every,
                         o.adapt_every <= 0 || o.adapt_swaps <= 0 ? " - but the adaptive tier is off" : "");
    }

    bool split_ring_decided = false;
    auto decide_split_ring = [&]() {
        if (split_ring_decided || !o.serve || !multi_gpu || host_res.empty()) return;
        split_ring_decided = true;
        int64_t res_n = 0;
        for (const int32_t r : host_res) res_n += r >= 0;
        const double res_share = (double) res_n / (double) host_res.size();
        const int ring = hero::program::split_ring_slots(std::getenv("HERO_SPLIT_RING"), res_share);
        if (ring > 0) {
            hero::prefill::Prefill::set_ring_override(ring);
            std::fprintf(stderr, "hero serve: layer split: %.0f%% of the experts resident, the prompt path's "
                                 "streamed ring %d slots\n", 100.0 * res_share, ring);
        }
    };
    if (o.resident_cpu_experts) {
        int64_t lend_from = -1;
        if (o.prefill_chunk > 0 && !o.no_prefill_borrow && d_res != nullptr && xcache.slots() > 0) {
            int64_t chunk = o.prefill_chunk;
            const int64_t k = plan_lend(chunk);
            if (k > 0) lend_from = xcache.slots() - k;
        }

        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        for (auto& st : stages)
            for (int64_t l = st->lb; l < st->le; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (st->cache.slot_of(l, e) >= 0) stage_pairs.emplace_back((int32_t) l, (int32_t) e);

        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (remote_experts[(size_t) r].holds(l, (int32_t) e)) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
        }

        std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_lends;
        decide_split_ring();
        if (pf_borrow && d_res != nullptr && o.prefill_chunk > 0 && multi_gpu && !stages.empty()) {
            const int64_t bound = o.prefill_auto ? auto_ceiling : o.prefill_chunk;
            static const bool own_ok = [] {
                const char* v = std::getenv("HERO_SPLIT_OWN_BUFFERS");
                return v == nullptr || v[0] != '0';
            }();
            for (size_t i = 0; i <= stages.size(); ++i) {
                hero::core::ExpertCache& xc = i == 0 ? xcache : stages[i - 1]->cache;
                const hero::core::SessionState& ses = i == 0 ? ss : stages[i - 1]->ss;
                const int64_t dev = i == 0 ? -1 : stages[i - 1]->dev;
                const int64_t lb = i == 0 ? 0 : stages[i - 1]->lb;
                const int64_t le = i == 0 ? split_at[0] : stages[i - 1]->le;
                if (xc.slots() <= 0 || le <= lb) continue;
                const uint64_t need = hero::prefill::Prefill::bytes_needed(g, ses, bound);
                if (own_ok) {
                    const hero::core::OnDevice on(dev);
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                        if ((uint64_t) fb >= need + (3ull << 29)) continue;
                    } else (void) cudaGetLastError();
                }

                int64_t k = hero::program::split_lend_slots(
                    xc.slots(), xc.bytes(), xc.slot_offsets(),
                    (uint64_t) hero::kernels::cpu::expert_layout().max_blob, need);
                k = std::min(k, xc.slots() - 128);
                if (o.prefill_auto) k = std::min(k, kAutoLendPct * xc.slots() / 100);
                if (k <= 0) continue;
                std::vector<std::pair<int32_t, int32_t>> region;
                for (int64_t l = lb; l < le; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (xc.slot_of(l, e) >= xc.slots() - k) region.emplace_back((int32_t) l, (int32_t) e);
                std::sort(region.begin(), region.end(),
                          [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                              return xc.slot_of(a.first, a.second) > xc.slot_of(b.first, b.second);
                          });
                if (!region.empty()) stage_lends.push_back(std::move(region));
            }
            src.stage_lend_regions(std::move(stage_lends));
        }
        {
            std::vector<std::string> drop;
            for (const std::string& d : {o.pack, o.mtp}) {
                std::error_code ec;
                if (d.empty()) continue;
                if (std::filesystem::is_regular_file(d, ec)) { drop.push_back(d); continue; }
                for (const auto& f : std::filesystem::directory_iterator(d, ec))
                    if (f.is_regular_file(ec)) drop.push_back(f.path().string());
            }
            src.set_extra_drop_files(std::move(drop));
        }
        const std::vector<std::pair<int32_t, int32_t>>& rank_all = profile_all.empty() ? profile : profile_all;
        bool resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, lend_from,
                                                    o.resident_headroom, o.resident_budget, &rank_all);
        std::string whole_err;
        if (!resident_ok && o.resident_soft) {

            whole_err = err;
            resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, -1, o.resident_headroom,
                                                   hero::core::FileExpertSource::kResidentWhatFits, &rank_all);
            if (resident_ok)
                std::fprintf(stderr, "hero generate: WARNING: the whole resident RAM mode does not fit (%s); %.2f "
                                     "GiB of the experts the GPU does not hold, the hottest by the expert profile, are "
                                     "kept in RAM and the rest are read from the model folder through the OS file "
                                     "cache\n",
                             whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
            else
                err = whole_err + "; " + err;
        }

        bool startup_kept = false;
        if (src.startup_unbuffered()) {
            std::string why;
            const auto end_t0 = std::chrono::steady_clock::now();
            startup_kept = !src.end_startup_unbuffered(why);
            if (startup_kept) std::fprintf(stderr, "hero generate: WARNING: %s\n", why.c_str());
            else
                std::fprintf(stderr, "hero generate: the startup reads are done: experts.bin mapped again (%.0f ms)\n",
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - end_t0).count());
        }

        if (resident_ok && lend_from >= 0 && (o.prefill_chunk > 8192 || o.resident_budget > 0) && xcache.slots() > lend_from &&
            src.resident_lent_slots() < xcache.slots() - lend_from)
            std::fprintf(stderr, "hero generate: WARNING: a prompt chunk of %lld tokens lends %lld cache slots to the "
                                 "prompt path, but only %lld of their experts fit in RAM: the others are read from the "
                                 "SSD on every chunk, and prompts can read ~3x slower than with --prefill auto (#669). "
                                 "%s keeps them all in RAM\n",
                         (long long) o.prefill_chunk, (long long) (xcache.slots() - lend_from),
                         (long long) src.resident_lent_slots(),
                         o.resident_budget > 0 ? "A larger --resident-budget-gib (the lend region comes after the ranked experts), or a smaller --prefill,"
                                               : "A smaller --prefill, or auto,");
        if (resident_ok) {

            if (o.adapt_async && !src.reserve_exchanges(2 * std::min<int64_t>(o.adapt_swaps, 96), err,
                                                        std::min<int64_t>(o.adapt_swaps, 96)))
                adapt_async_off(err.c_str());

            if (o.adapt_async && !src.exchange_pinned())
                adapt_async_off("the exchange buffers could not be page-locked");
            if (o.adapt_every > 0 && o.adapt_swaps > 0 &&
                !src.reserve_exchanges(std::min<int64_t>(o.adapt_swaps, 96), err)) {
                std::fprintf(stderr, "hero generate: CPU expert residency: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "hero generate: resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                                 "cache; adaptive swaps %s\n",
                         (double) src.resident_bytes() / 1073741824.0,
                         src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                         (long long) xcache.resident(),
                         o.adapt_every > 0 && o.adapt_swaps > 0 ? "exchange them with the GPU cache (no file reads)"
                                                                : "off");
        } else if (o.resident_soft) {
            std::fprintf(stderr, "hero generate: WARNING: the resident RAM mode does not fit (%s); the experts the "
                                 "GPU does not hold are read from the model folder through the OS file cache "
                                 "(--mmap-experts), which is slower when the RAM cannot keep them\n", err.c_str());
        } else if (o.resident_budget > 0) {

            std::fprintf(stderr, "hero generate: WARNING: the RAM budget (--resident-budget-gib) cannot be kept (%s); "
                                 "every expert the GPU does not hold is read from the model files %s "
                                 "(--mmap-experts), which is slower\n", err.c_str(),
                         src.unbuffered() ? "with unbuffered I/O" : "through the OS file cache");
        } else {
            std::fprintf(stderr, "hero generate: CPU expert residency: %s\n", err.c_str());
            return 1;
        }

#if defined(_WIN32) || defined(__linux__)
        if (o.mmap_experts && o.resident_budget > 0 && !startup_kept) {
            std::string why;
            const bool was = src.unbuffered();
            const bool ub = src.recheck_unbuffered(why);
            std::fprintf(stderr, "hero generate: the file tier reads %s%s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", ub == was ? "" : " (changed)", why.c_str());

            if (!ub && [] { const char* v = std::getenv("HERO_PROMPT_DIRECT"); return v != nullptr && v[0] == '1'; }()) {
                std::string pw;
                const bool pd = src.open_prompt_direct(pw);
                std::fprintf(stderr, "hero generate: the prompt path's expert reads %s\n",
                             pd ? "go unbuffered (HERO_PROMPT_DIRECT=1)" : ("stay buffered: " + pw).c_str());
            }
        }
#endif
    }

    if (o.adapt_async && !src.complement_ready() && srcp != &arena_src) adapt_async_off("the resident RAM mode is not running");

    if (srcp == &src && src.unbuffered() && std::getenv("HERO_KEEP_MAPPING") == nullptr) {
        std::string why;
        const bool dropped = src.drop_mapping(why);
        std::fprintf(stderr, "hero generate: the mapped view of the experts %s (%s)\n",
                     dropped ? "is closed" : "stays open", why.c_str());

        if (dropped && src.gguf_mode() && !o.ple_gguf.empty() && o.ple_io != "direct")
            std::fprintf(stderr, "hero generate: note: --ple-io %s keeps %s mapped; if that shard holds experts, their "
                                 "reads stay serialized (--ple-io direct, the default, keeps no mapping)\n",
                         o.ple_io.c_str(), o.ple_gguf.c_str());
    }

    auto share_default_ok = [&]() -> bool {
        hero::prefill::share_rules::ShareMemory sm;
        hero::core::detail::HostMemory hm;
        if (hero::core::detail::host_available_memory(hm)) {
            sm.avail_ram = hm.available;
            sm.avail_commit = hm.commit == ~uint64_t{0} ? hero::prefill::share_rules::kUnknown : hm.commit;
        }
        sm.buffer_bytes = (uint64_t) (1024 + 8 * g.n_expert) * (uint64_t) g.n_embd * 4 + (256ull << 20);
        if (srcp == &src) {
            const auto& lay = hero::kernels::cpu::expert_layout();
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (xcache.slot_of(l, e) < 0 && src.resident_blob(l, e) == nullptr && !src.transient(l, e))
                        sm.inplace_bytes += (uint64_t) lay.blob_bytes(l);
        }
        const auto v = hero::prefill::share_rules::default_share_memory_verdict(sm);
        if (v.arm) return true;
        const char* ev = std::getenv("HERO_PREFILL_CPU_SHARE");
        if (ev == nullptr)
            std::fprintf(stderr, "hero: the CPU prefill share is not armed by default: %s. HERO_PREFILL_CPU_SHARE=auto "
                                 "turns it on anyway\n", v.why.c_str());
        else if (std::strcmp(ev, "0") != 0)
            std::fprintf(stderr, "hero: WARNING HERO_PREFILL_CPU_SHARE=%s is set and kept, but %s: the share can slow "
                                 "prompts or fail on a machine this short of memory (HERO_PREFILL_CPU_SHARE=0 turns it off)\n",
                         ev, v.why.c_str());
        return false;
    };
    std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> timeline_host(nullptr, &cudaFreeHost);
    auto attach_timeline = [&]() {
        if (!profile_text) return true;
        const auto* plan = drive.d.plan;
        if (!plan || !plan->staging || !plan->staging_cap || !drive.d.cache_base || !drive.d.host_res ||
            drive.d.remote_count || drive.d.peer || drive.d.fs || multi_gpu || o.batch ||
            std::all_of(host_res.begin(), host_res.end(), [](int32_t slot) { return slot >= 0; })) {
            std::fprintf(stderr, "hero: FULCRUM_PROFILE cannot bypass host routing or use an auxiliary cache\n");
            return false;
        }
        timeline.slots = std::min<int64_t>(timeline.slots, plan->staging_cap);
        if (timeline.lfu) {
            if (srcp != &src || src.complement_ready() || !src.gguf_mode() || drive.d.lookahead ||
                xcache.slots() <= 0 || xcache.slots() > INT32_MAX) {
                std::fprintf(stderr, "hero: LFU needs mapped GGUF experts without lookahead or a resident complement\n");
                return false;
            }
            try {
                std::vector<uint64_t> room(size_t(xcache.slots()));
                for (int s = 0; s < xcache.slots(); ++s) room[s] = xcache.slot_room(s);
                timeline.lfu->init(hero::kernels::cpu::expert_layout().bytes, int(g.n_expert), host_res, room);
                std::fprintf(stderr, "Fulcrum LFU enabled with %lld ranked seed slots\n", (long long) xcache.slots());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hero: LFU setup failed: %s\n", e.what());
                return false;
            }
        }
        const auto max_blob = hero::kernels::cpu::expert_layout().max_blob;
        if (timeline.slots > 0) {
            void* pinned = nullptr;
            if (hero::core::host_alloc_guarded(&pinned, max_blob * timeline.slots, cudaHostAllocDefault) != cudaSuccess) {
                std::fprintf(stderr, "hero: cannot allocate pinned Fulcrum staging buffers\n");
                return false;
            }
            timeline_host.reset(static_cast<uint8_t*>(pinned));
            timeline.bounce = timeline_host.get();
        }
        if (!timeline.open_trace(trace_path)) {
            std::fprintf(stderr, "hero: cannot open FULCRUM_TRACE for writing\n");
            return false;
        }
        drive.d.timeline = &timeline;
        std::fprintf(stderr, "hero: Fulcrum Algorithm 1 enabled with profile %s and %d DMA slots\n",
                     profile_text, timeline.slots);
        return true;
    };
    if (o.serve) {
        if (o.spec < 2 || o.prefill_chunk <= 0 ||
            (graph_hits && (thits.d_res == nullptr || host_res.empty()))) {
            std::fprintf(stderr, "hero serve: needs --spec T and --prefill CHUNK (and a fillable "
                                 "--expert-cache; the graphed hit path additionally needs --expert-profile P)\n");
            return 2;
        }

        const bool use_mtp = !o.mtp.empty();

        std::vector<hero::core::RemoteExperts*> prefill_helpers;
        for (int r = 0; r < drive.d.remote_count; ++r) prefill_helpers.push_back(drive.d.remote[r]);
        std::unique_ptr<hero::core::RemotePrefillSource> prefill_helper_src;
        hero::core::ExpertSource* prefill_src = srcp;
        uint64_t helper_blobs_before = 0, helper_bytes_before = 0;
        if (const char* hv = std::getenv("HERO_PREFILL_HELPER_SOURCE"); hv != nullptr && std::atoi(hv) != 0 &&
            srcp != nullptr && !multi_gpu && stages.empty() && o.batch <= 0 && !prefill_helpers.empty()) {
            prefill_helper_src = std::make_unique<hero::core::RemotePrefillSource>(*srcp, prefill_helpers);
            prefill_src = prefill_helper_src.get();
            std::fprintf(stderr, "hero serve: the prompt path reads the experts a helper cache holds from that "
                                 "cache (HERO_PREFILL_HELPER_SOURCE)\n");
        }
        hero::prefill::Prefill sp;

        struct RamAdapt2 {
            bool on = false;
            float prompt_w = 0.25f, cached_w = 0.15f;
            int per_layer = 2;
            int skip_top = 2;
            int64_t installed = 0;
            std::vector<float> seed;
        } ram_adapt2;
        {
            const char* v = std::getenv("HERO_RAM_ADAPT2");
            ram_adapt2.on = v != nullptr && std::atoi(v) != 0;
            if (const char* w = std::getenv("HERO_RAM_ADAPT_PROMPT_W")) ram_adapt2.prompt_w = (float) std::max(0.0, std::atof(w));
            if (const char* w = std::getenv("HERO_RAM_ADAPT_CACHED_W")) ram_adapt2.cached_w = (float) std::clamp(std::atof(w), 0.0, 1.0);
            if (const char* w = std::getenv("HERO_RAM_ADAPT_PER_LAYER")) ram_adapt2.per_layer = std::max(1, std::atoi(w));
            if (const char* w = std::getenv("HERO_RAM_ADAPT_SKIP_TOP")) ram_adapt2.skip_top = std::max(0, std::atoi(w));
        }

#if defined(_WIN32)
        {
            MEMORYSTATUSEX cs{};
            cs.dwLength = sizeof cs;
            if (GlobalMemoryStatusEx(&cs)) {
                const uint64_t planned = (o.prompt_cache > 0 ? (uint64_t) std::max<int64_t>(o.conversation_cache_mib, 0) << 20 : 0) +
                                         (2ull << 30);
                const auto cv = hero::platform::host_limits::commit_verdict((uint64_t) cs.ullAvailPageFile,
                                                                              (uint64_t) cs.ullTotalPageFile, planned, 4ull << 30);
                std::fprintf(stderr, "hero serve: Windows commit: %.1f GiB left of a %.1f GiB limit (RAM + page file)\n",
                             (double) cs.ullAvailPageFile / 1073741824.0, (double) cs.ullTotalPageFile / 1073741824.0);
                if (cv.warn) std::fprintf(stderr, "hero serve: %s\n", cv.text.c_str());
            }
        }
#endif
        const bool share_pool = o.batch <= 0 && !o.no_pool;
        bool share_has_work = hero::prefill::share_rules::default_share_has_work(
            (int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert));
        if (!share_has_work)
            std::fprintf(stderr, "hero serve: every expert is in the GPU cache (%lld of %lld): the CPU prefill share has "
                                 "nothing to take, so it is not armed by default (HERO_PREFILL_CPU_SHARE=auto forces it)\n",
                         (long long) xcache.slots(), (long long) (g.n_layers * g.n_expert));
        if (share_pool && stages.empty() && !multi_gpu && share_has_work && !share_default_ok()) share_has_work = false;
        hero::prefill::Prefill::arm_cpu_share(share_pool, share_pool && stages.empty() && !multi_gpu && share_has_work);
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        int32_t lend_first = -1;

        struct PfPart {
            hero::core::ExpertCache* cache = nullptr;
            const hero::core::SessionState* ses = nullptr;
            hero::prefill::Prefill* sp = nullptr;
            int dev = -1;
            int64_t lb = 0, le = 0;
            int32_t first = -1;
            int32_t first_now = -1;
            int64_t lent_chunk = 0;
            std::vector<std::pair<int32_t, int32_t>> lent;
        };

        auto cache_slots_for = [&](const hero::core::ExpertCache& xc, uint64_t need) -> int64_t {
            return hero::program::split_lend_slots(xc.slots(), xc.bytes(), xc.slot_offsets(),
                                                     (uint64_t) hero::kernels::cpu::expert_layout().max_blob, need);
        };
        auto part_slots = [&](const PfPart& p, int64_t c) -> int64_t {
            return cache_slots_for(*p.cache, hero::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr));
        };
        auto part_bytes = [&](const PfPart& p, int32_t first) -> uint64_t {
            hero::core::ExpertCache& xc = *p.cache;
            return xc.slot_offsets() ? (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[first])
                                     : (uint64_t) (xc.slots() - first) *
                                           (uint64_t) hero::kernels::cpu::expert_layout().max_blob;
        };

        decide_split_ring();
        std::vector<PfPart> pf_parts;
        int64_t pf_plan_chunk = 0;

        if (pf_borrow && d_res != nullptr) {
            pf_parts.push_back({&xcache, &ss, &sp, -1, 0, multi_gpu ? split_at[0] : g.n_layers, -1, -1, 0, {}});
            for (auto& st : stages)
                pf_parts.push_back({&st->cache, &st->ss, &st->sp, st->dev, st->lb, st->le, -1, -1, 0, {}});

            auto fits_one = [&](const PfPart& p, int64_t c, bool cap) -> bool {
                const int64_t k = part_slots(p, c);
                if (k <= 0 || k + 128 > p.cache->slots()) return false;
                return !(cap && k * 100 > kAutoLendPct * p.cache->slots());
            };

            auto fits = [&](int64_t c, bool cap, const PfPart* only = nullptr) -> bool {
                if (only != nullptr) return fits_one(*only, c, cap);
                for (const PfPart& p : pf_parts)
                    if (!fits_one(p, c, cap)) return false;
                return true;
            };

            constexpr int64_t kRingMin = 16;

            const int64_t kBlob = (int64_t) hero::kernels::cpu::expert_layout().max_blob;
            auto ring_room = [&](int64_t c, const PfPart* only, int64_t cap) -> int64_t {
                int64_t room = cap;
                for (const PfPart& p : pf_parts) {
                    if (only != nullptr && &p != only) continue;

                    const int64_t budget = std::max<int64_t>(0, std::min(p.cache->slots() - 128,
                                                                        kAutoLendPct * p.cache->slots() / 100));
                    const uint64_t avail = part_bytes(p, (int32_t) (p.cache->slots() - budget));
                    const uint64_t nonring = hero::prefill::Prefill::bytes_needed_no_ring(g, *p.ses, c, srcp != nullptr);
                    room = std::min(room, (int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) kBlob));
                }
                return room;
            };

            auto old_pick = [&](const PfPart* only) -> int64_t {
                hero::prefill::Prefill::set_ring_budget(0, 0);
                static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
                for (const int64_t c : kAutoChunks) {
                    if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) continue;
                    if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) continue;
                    if (fits(c, true, only)) return c;
                }
                return 0;
            };
            auto scan = [&](const PfPart* only) -> int64_t {
                if (!o.prefill_auto) {
                    for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                        if (fits(c, false, only)) return c;
                    return 0;
                }
                if (!hero::prefill::Prefill::ring_bytes_enabled()) return old_pick(only);
                const int64_t small = old_pick(only);
                const int64_t cap = hero::prefill::Prefill::ring_cap_for(small);
                auto probe = [&](int64_t floor) -> int64_t {
                    return biggest_chunk(auto_ceiling, [&](int64_t t) -> bool {
                        const int64_t room = ring_room(t, only, cap);
                        if (room < floor) return false;
                        hero::prefill::Prefill::set_ring_budget((int) room, 0);

                        return fits(t, true, only);
                    });
                };
                int64_t c = probe(cap);
                if (c == 0 && cap < hero::prefill::Prefill::ring_default_slots()) c = probe(kRingMin);
                return std::max(c, small);
            };
            int64_t chunk = scan(nullptr);

            const int64_t alone = pf_parts.size() > 1 ? scan(&pf_parts[0]) : chunk;

            if (chunk > 0 && o.prefill_auto && hero::prefill::Prefill::ring_bytes_enabled()) {

                const int64_t small = old_pick(nullptr);
                hero::prefill::Prefill::set_ring_budget(
                    small >= chunk ? 0 : (int) ring_room(chunk, nullptr, hero::prefill::Prefill::ring_cap_for(small)),
                    small);
            }

            const int64_t chunk_vram = chunk;
            if (chunk > 0 && o.prefill_auto && hero::prefill::Prefill::ring_bytes_enabled()) {
                const int64_t small0 = old_pick(nullptr);
                const int64_t cap0 = hero::prefill::Prefill::ring_cap_for(small0);
                const int64_t ring0 = small0 >= chunk ? 0 : ring_room(chunk, nullptr, cap0);
                auto restore_ring = [&] { hero::prefill::Prefill::set_ring_budget((int) ring0, small0); };
                restore_ring();
                uint64_t gc_bytes = 0;
                int64_t gc_slots = 0;
                for (const PfPart& p : pf_parts) {
                    gc_bytes += (uint64_t) std::max<int64_t>(0, (int64_t) p.cache->bytes());
                    gc_slots += p.cache->slots();
                }
                chunk = host_plan_chunk(
                    chunk, gc_bytes, gc_slots, [&](int64_t c) { return fits(c, true, nullptr); },
                    [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                        bytes = 0;
                        slots = 0;
                        for (const PfPart& p : pf_parts) {
                            const int64_t k = part_slots(p, c);
                            if (k <= 0) continue;
                            slots += k;
                            bytes += part_bytes(p, (int32_t) (p.cache->slots() - k));
                        }
                    },
                    [&](int64_t c) { return ring_room(c, nullptr, cap0); }, restore_ring);
            }

            if (chunk > 0 && chunk != chunk_vram) {
                pf_plan_chunk = chunk;
                chunk = chunk_vram;
            }
            if (chunk > 0 && alone > chunk_vram) {
                for (size_t i = 1; i < pf_parts.size(); ++i) {
                    const PfPart& p = pf_parts[i];
                    if (fits_one(p, alone, o.prefill_auto)) continue;
                    const int dev = p.dev < 0 ? 0 : p.dev;
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                        (void) cudaGetLastError();
                        prop.name[0] = 0;
                    }
                    const std::string pct =
                        o.prefill_auto ? ", and lend at most " + std::to_string(kAutoLendPct) + "%" : "";
                    std::fprintf(stderr, "hero serve: WARNING: prompt chunk %lld tokens, not %lld: CUDA%d (%s) "
                                         "has %lld expert-cache slots, and a %lld-token chunk borrows %lld of them "
                                         "(it must keep 128%s) - prompts read slower than on CUDA0 alone (#448)\n",
                                 (long long) chunk_vram, (long long) alone, dev, prop.name,
                                 (long long) p.cache->slots(), (long long) alone,
                                 (long long) part_slots(p, alone), pct.c_str());

                    std::fprintf(stderr, "hero serve:   a card this small can serve as a helper expert cache "
                                         "instead of a split stage: without --layer-split, with %s "
                                         "(docs/SECOND_GPU.md)\n",
                                 dev == 1 ? "--expert-cache-device1 N" : "--expert-cache-device1..3 N, in order");
                }
            }
            if (chunk > 0) {
                if (o.prefill_auto)

                {
                    std::fprintf(stderr, "hero serve: prompt chunk auto: %lld tokens, a %lld-slot ring\n",
                                 (long long) chunk,
                                 (long long) hero::prefill::Prefill::ring_slots_for(chunk));
                    if (pf_plan_chunk > 0)
                        std::fprintf(stderr, "hero serve: prompts longer than %lld tokens read in equal chunks of at most %lld "
                                             "(the host-aware plan); shorter ones in one chunk\n",
                                     (long long) chunk, (long long) pf_plan_chunk);
                }
                else if (chunk != o.prefill_chunk)
                    std::fprintf(stderr, "hero serve: prompt chunk %lld -> %lld tokens so its buffers fit in "
                                         "every expert cache\n", (long long) o.prefill_chunk, (long long) chunk);
                o.prefill_chunk = chunk;
                for (PfPart& p : pf_parts) {
                    p.first = (int32_t) (p.cache->slots() - part_slots(p, chunk));
                    p.first_now = p.first;
                }

                static const bool own_ok = [] {
                    const char* v = std::getenv("HERO_SPLIT_OWN_BUFFERS");
                    return v == nullptr || v[0] != '0';
                }();
                if (pf_parts.size() > 1 && own_ok) {
                    for (PfPart& p : pf_parts) {
                        const hero::core::OnDevice on(p.dev);
                        size_t fb = 0, tb = 0;
                        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                        const uint64_t need = hero::prefill::Prefill::bytes_needed(g, *p.ses, chunk, srcp != nullptr);
                        if ((uint64_t) fb >= need + (3ull << 29)) {
                            std::fprintf(stderr, "hero serve:   CUDA%d keeps its own prompt buffers (%.2f GiB of "
                                                 "%.2f GiB free): no loan\n", p.dev < 0 ? 0 : p.dev,
                                         (double) need / 1073741824.0, (double) fb / 1073741824.0);
                            p.first = -1;
                            p.first_now = -1;
                        }
                    }
                }
                lend_first = pf_parts[0].first;
                borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            } else if (o.prefill_auto) {
                o.prefill_chunk = 1024;
            } else if (pf_parts.size() > 1) {

                std::fprintf(stderr, "hero serve: no stage can lend the prompt path its %lld-token buffers, so "
                                     "each stage allocates its own:\n", (long long) o.prefill_chunk);
                for (const PfPart& p : pf_parts)
                    std::fprintf(stderr, "hero serve:   CUDA%d has %lld slots, and a %lld-token chunk needs "
                                         "the last %lld of them\n", p.dev < 0 ? 0 : p.dev,
                                 (long long) p.cache->slots(), (long long) o.prefill_chunk,
                                 (long long) part_slots(p, o.prefill_chunk));
            }
        } else if (o.prefill_auto && d_res == nullptr) {
            o.prefill_chunk = 1024;
        }
        if (o.prefill_head_alias) {
            for (PfPart& p : pf_parts) {
                p.first = p.cache->slots() > 1 ? 1 : -1;
                p.first_now = p.first;
            }
            lend_first = pf_parts[0].first;
            borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
            borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            static constexpr int64_t candidates[] = {2048, 1536, 1024, 512};
            for (const int64_t candidate : candidates)
                if (hero::prefill::Prefill::bytes_needed(g, ss, candidate) + (512ull << 20) <=
                    free_b + borrow_bytes) {
                    o.prefill_chunk = candidate;
                    break;
                }
            std::fprintf(stderr, "hero serve: prompt chunk head alias: %lld tokens with %lld MiB borrowed and "
                                 "%lld MiB free\n",
                         (long long) o.prefill_chunk, (long long) (borrow_bytes >> 20), (long long) (free_b >> 20));
        }
#if defined(HERO_GPU_METAL)

        for (PfPart& p : pf_parts) { p.first = -1; p.first_now = -1; }
        lend_first = -1;
        borrow = nullptr;
        borrow_bytes = 0;
#endif
        bool any_loan = borrow != nullptr;
        for (size_t i = 1; i < pf_parts.size(); ++i) any_loan = any_loan || pf_parts[i].first >= 0;
        if (nib::any_on()) {

            std::string why;
            const int64_t expect = o.prefill_auto ? auto_ceiling : nib_chunk_asked;
            if (any_loan) why = "the prompt path borrows expert-cache slots (a loan is refilled with GGUF blobs)";
            else if (o.prefill_chunk != expect)
                why = "the prompt chunk is " + std::to_string(o.prefill_chunk) + " tokens, not the " + std::to_string(expect) +
                      " it is without the switch when nothing limits it (that would change the replies' bits; an explicit "
                      "--prefill N that fits keeps N)";
            else if (pf_plan_chunk > 0)
                why = "the host-aware plan reads long prompts in chunks of " + std::to_string(pf_plan_chunk) + " tokens";
            std::string room;
            for (size_t i = 0; why.empty() && i <= stages.size(); ++i) {
                const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                const hero::core::OnDevice on(dev);
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                char b[64];
                std::snprintf(b, sizeof b, "CUDA%d %.2f GiB", dev < 0 ? 0 : dev, (double) fb / 1073741824.0);
                room += (room.empty() ? "" : ", ") + std::string(b);
            }
            if (!why.empty()) {
                std::fprintf(stderr, "hero serve: HERO_EXPERT_NIBBLE refuses the start: %s (HERO_EXPERT_NIBBLE_SKIP=<layers> "
                                     "keeps some layers' GGUF blocks and their smaller slots)\n", why.c_str());
                return 1;
            }
            std::fprintf(stderr, "hero serve: HERO_EXPERT_NIBBLE: prompt chunk %lld, no loan; free after the prompt "
                                 "buffers: %s\n", (long long) o.prefill_chunk, room.c_str());
        }
        if (any_loan) {
            if (borrow != nullptr)
                std::fprintf(stderr, "hero serve: the prompt path borrows %lld CUDA0 cache slots (%.2f GiB)\n",
                             (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
            for (size_t i = 1; i < pf_parts.size(); ++i)
                if (pf_parts[i].first >= 0) std::fprintf(stderr, "hero serve:   CUDA%d prompt path borrows %lld of its %lld slots (%.2f GiB)\n",
                             pf_parts[i].dev, (long long) (pf_parts[i].cache->slots() - pf_parts[i].first),
                             (long long) pf_parts[i].cache->slots(),
                             (double) part_bytes(pf_parts[i], pf_parts[i].first) / 1073741824.0);

            if (multi_gpu && src.complement_ready()) {
                int64_t borrowed = borrow != nullptr ? xcache.slots() - lend_first : 0;
                for (size_t i = 1; i < pf_parts.size(); ++i)
                    if (pf_parts[i].first >= 0) borrowed += pf_parts[i].cache->slots() - pf_parts[i].first;
                const int64_t kept = src.resident_lent_slots();
                std::fprintf(stderr, "hero serve: lend sizing: the prompt path borrows %lld slots (ring %lld slots at "
                                     "chunk %lld), %lld of them keep their experts in RAM too\n",
                             (long long) borrowed,
                             (long long) hero::prefill::Prefill::ring_slots_for(o.prefill_chunk),
                             (long long) o.prefill_chunk, (long long) kept);
                if (kept < borrowed)
                    std::fprintf(stderr, "hero serve: WARNING: %lld of the %lld borrowed slots have no RAM copy: "
                                         "their experts are streamed from the model file during every chunk\n",
                                 (long long) (borrowed - kept), (long long) borrowed);
            }
        } else {
            std::fprintf(stderr, "hero serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
        }
        rss_probe("the prompt path set up");

        auto init_prompt_paths = [&]() -> int {
            for (size_t i = 0; i < stages.size(); ++i) {
                GpuStage& st = *stages[i];
                st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
                const hero::core::OnDevice on(st.dev);
                void* sb = nullptr;
                uint64_t sbb = 0;

                if (i + 1 < pf_parts.size() && pf_parts[i + 1].first >= 0) {
                    sb = st.cache.device_slot(pf_parts[i + 1].first);
                    sbb = part_bytes(pf_parts[i + 1], pf_parts[i + 1].first);
                }
                if (share_pool) st.sp.set_cpu_pool(&pool);
                if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream,
                                err, sb, sbb)) {
                    err = "layer split, CUDA" + std::to_string(st.dev) + " prompt path: " + err;
                    return err.find("do not fit") != std::string::npos ? 2 : 1;
                }
            }
            if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
            if (share_pool) sp.set_cpu_pool(&pool);
            if (!sp.init(wt, g, ss, prefill_src, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes,
                         o.prefill_head_alias))
                return err.find("do not fit") != std::string::npos ? 2 : 1;
            return 0;
        };
        static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512};
        {

            const int64_t kHeadroom = 512ll << 20;
            auto own_fits = [&](int64_t c, int& dev_out, int64_t& need_out, int64_t& free_out) -> bool {
                for (size_t i = 0; i <= stages.size(); ++i) {
                    const bool loan = i == 0 ? borrow != nullptr : (i < pf_parts.size() && pf_parts[i].first >= 0);
                    if (loan) continue;
                    const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                    const hero::core::OnDevice on(dev);
                    size_t fb = 0, tb = 0;
                    cudaMemGetInfo(&fb, &tb);
                    const int64_t need = (int64_t) hero::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[i - 1]->ss, c, srcp != nullptr);
                    if (need + kHeadroom > (int64_t) fb) {
                        dev_out = dev < 0 ? 0 : dev; need_out = need; free_out = (int64_t) fb;
                        return false;
                    }
                }
                return true;
            };
            int dev = 0;
            int64_t need = 0, fb = 0;
            if (!own_fits(o.prefill_chunk, dev, need, fb)) {
                int64_t c = 0;
                for (const int64_t s : kStepChunks) {
                    int d2 = 0;
                    int64_t n2 = 0, f2 = 0;
                    if (s < o.prefill_chunk && own_fits(s, d2, n2, f2)) { c = s; break; }
                }
                if (c > 0) {
                    std::fprintf(stderr, "hero serve: a %lld-token chunk's prompt buffers need %lld MiB on CUDA%d, "
                                         "%lld MiB free: %lld-token chunks\n", (long long) o.prefill_chunk,
                                 (long long) (need >> 20), dev, (long long) (fb >> 20), (long long) c);
                    o.prefill_chunk = c;
                }
            }
        }
        mem_mark("before the prompt path init");
        for (;;) {
            const int r = init_prompt_paths();
            if (r == 0) break;
            int64_t next = 0;
            for (const int64_t c : kStepChunks)
                if (c < o.prefill_chunk) { next = c; break; }
            if (r == 2 && next > 0) {
                std::fprintf(stderr, "hero serve: %s: trying a %lld-token chunk\n", err.c_str(), (long long) next);

                for (auto& stp : stages) {
                    const hero::core::OnDevice on(stp->dev);
                    stp->sp.reset();
                    (void) cudaGetLastError();
                }
                sp.reset();
                (void) cudaGetLastError();
                o.prefill_chunk = next;
                if (any_loan) {
                    for (PfPart& p : pf_parts)
                        if (p.first >= 0) {
                            p.first = (int32_t) (p.cache->slots() - part_slots(p, next));
                            p.first_now = p.first;
                        }
                    lend_first = pf_parts[0].first;
                    borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                    borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
                }
                err.clear();
                continue;
            }
            std::fprintf(stderr, "hero serve: %s\n", err.c_str());
            if (err.find("fit") != std::string::npos)
                std::fprintf(stderr, "hero serve: the GPU has too little free VRAM for the prompt path: turn images "
                                     "off (setup: --vision no), close other programs using the GPU, use a shorter "
                                     "context, or read prompts in smaller chunks (--prefill 512)\n");
            return 1;
        }
        if (peer.valid() && o.peer_prefill_rows != 0) {
            const int64_t rows = o.peer_prefill_rows > 0 ? o.peer_prefill_rows : o.prefill_chunk * K / 2;
            if (!sp.set_peer(&peer, rows, err)) {
                std::fprintf(stderr, "hero serve: %s - the prompt path stays on the primary GPU\n", err.c_str());
                err.clear();
                (void) cudaGetLastError();
            }
        }

        if (multi_gpu && !stages.empty()) {
            std::vector<std::pair<hero::prefill::Prefill*, int>> paths{{&sp, 0}};
            for (const auto& st : stages) paths.emplace_back(&st->sp, st->dev);
            for (size_t i = 0; i < paths.size(); ++i) {
                const hero::core::OnDevice on(paths[i].second);
                if (!paths[i].first->set_stage_helper(paths[(i + 1) % paths.size()].first, err)) {
                    std::fprintf(stderr, "hero serve: %s - stage %zu reads its prompts alone\n", err.c_str(), i);
                    err.clear();
                    (void) cudaGetLastError();
                }
            }
        }
        mem_mark("the head and the prompt path");

        int64_t split_small = 0, split_small_max = 0;
        if (multi_gpu && !pf_parts.empty() && !host_res.empty()) {
            const char* v = std::getenv("HERO_SPLIT_SMALL_OWN");
            const int64_t S = v ? request_chunk(std::atoll(v), o.prefill_chunk) : 0;
            const char* vm = std::getenv("HERO_SPLIT_SMALL_MAX");
            split_small = S;
            split_small_max = S > 0 ? std::max<int64_t>(S, vm ? std::atoll(vm) : S) : 0;
            int64_t evicted = 0;
            for (PfPart& p : pf_parts) {
                if (S <= 0 || p.first < 0) continue;
                const int32_t first_s = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - part_slots(p, S)));
                int64_t n = 0;
                for (int64_t l = p.lb; l < p.le; ++l)
                    for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                        int32_t& r = host_res[(size_t) (l * g.n_expert + ex)];
                        if (r >= first_s) { r = hero::core::kNotResident; ++n; }
                    }
                evicted += n;
                std::fprintf(stderr, "hero serve:   CUDA%d keeps %lld slots for %lld-token prompts (%lld experts "
                                     "no longer resident)\n", p.dev < 0 ? 0 : p.dev,
                             (long long) (p.cache->slots() - first_s), (long long) S, (long long) n);
            }
            if (evicted > 0) {
                if (d_res != nullptr)
                    res_put(d_res);
                for (auto& st : stages) {
                    const hero::core::OnDevice on(st->dev);
                    res_put(st->d_res);
                }
            }
        }
        kvg_start(borrow != nullptr ? (int64_t) lend_first : xcache.slots());

        constexpr int kPenaltyWindowCap = 4096;
        constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap * (size_t) hero::kernels::kVerifyMaxT;
        int32_t* d_hist = nullptr;
        std::vector<int32_t> hist_stage(kHistSlots, -1);
        const int hist_dev = last_st ? last_st->dev : -1;
        if (const hero::core::OnDevice on_h(hist_dev); cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "hero serve: the penalty-history allocation failed\n");
            return 1;
        }
        hero::core::Verifier ver;
        hero::core::VerifyHits vh;
        vh.d_res = thits.d_res;

        if (use_mtp && stages.empty() && thits.d_res != nullptr && std::getenv("HERO_ROUTE_RESIDENT") != nullptr &&
            std::getenv("HERO_ROUTE_RESIDENT_MTP") != nullptr && std::atoi(std::getenv("HERO_ROUTE_RESIDENT_MTP")) != 0) {
            const float margin = (float) std::atof(std::getenv("HERO_ROUTE_RESIDENT"));
            int lo = 6, hi = 9;
            if (const char* v = std::getenv("HERO_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &lo, &hi);
            if (margin > 0.0f) {
                mtp.set_route_resident(thits.d_res + (size_t) (g.n_layers - 1) * (size_t) g.n_expert, margin, lo, hi);
                std::fprintf(stderr, "hero generate: HERO_ROUTE_RESIDENT_MTP: the MTP draft's router is biased toward layer %lld's resident experts (margin %g, ranks %d-%d; experimental)\n",
                             (long long) (g.n_layers - 1), margin, lo, hi);
            }
        }
        vh.h_res = host_res.empty() ? nullptr : host_res.data();
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();
        vh.n_slots = xcache.slots();

        hero::core::Verifier ver_same;
        SplitDrive split_drive;
        auto stage_ver = [&](int st) -> hero::core::Verifier& {
            return st == 0 ? ver : split_same ? ver_same : stages[(size_t) st - 1]->ver;
        };
        const int n_stages = split_devs.empty() ? 1 : (int) split_at.size() + 1;

        const bool pipe = o.pipeline_windows > 0 && n_stages >= 2 && !split_same && (int) stages.size() == n_stages - 1;
        hero::core::Verifier ver_b;
        SplitDrive split_drive_b;
        std::vector<cudaStream_t> pl_stream(pipe ? (size_t) n_stages : 0, nullptr);

        auto stage_ver_p = [&](int st, int par) -> hero::core::Verifier& {
            if (st == 0) return par == 0 ? ver : ver_b;
            return par == 0 ? stages[(size_t) st - 1]->ver : stages[(size_t) st - 1]->ver_b;
        };
        if (pipe) {
            bool ok_p = true;
            ok_p = cudaStreamCreateWithFlags(&pl_stream[0], cudaStreamNonBlocking) == cudaSuccess;
            for (int st = 1; st < n_stages && ok_p; ++st) {
                const hero::core::OnDevice on(stages[(size_t) st - 1]->dev);
                ok_p = cudaStreamCreateWithFlags(&pl_stream[(size_t) st], cudaStreamNonBlocking) == cudaSuccess;
            }
            if (!ok_p) { std::fprintf(stderr, "hero serve: --pipeline-windows: stream creation failed\n"); return 1; }
            for (int st = 0; st < n_stages; ++st)
                for (int par = 0; par < 2; ++par) {
                    stage_ver_p(st, par).set_stream(pl_stream[(size_t) st]);
                    stage_ver_p(st, par).set_always_publish(true);
                }
        }
        if (n_stages > 1) {

            const int hrows = piped_mtp ? std::max<int>(hero::kernels::kVerifyMaxT, (1 + pm_drafts) * o.batch)
                            : !batch_mtp && o.batch_groups > 1 ? std::max<int>(hero::kernels::kVerifyMaxT, o.batch)
                                                               : hero::kernels::kVerifyMaxT;
            const size_t hb = (size_t) hrows * (size_t) hero::core::Verifier::handoff_floats(g) * sizeof(float);
            std::vector<float*> hand((size_t) n_stages - 1, nullptr);
            for (float*& h : hand) {
                float* hh = nullptr;
                if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: the layer-split hand-off allocation failed\n");
                    return 1;
                }
                std::memset(hh, 0, hb);
            }

            const bool overlap_asked = [] {
                const char* v = std::getenv("HERO_SPLIT_OVERLAP");
                return v != nullptr && std::atoi(v) != 0;
            }();

            const bool overlap = overlap_asked && !split_same && o.pipeline_windows == 0;
            if (overlap_asked && o.pipeline_windows > 0)
                std::fprintf(stderr, "hero serve: HERO_SPLIT_OVERLAP is off beside --pipeline-windows %d "
                                     "(that loop overlaps the stages itself)\n", o.pipeline_windows);
            std::vector<uint32_t*> hflag_h((size_t) n_stages - 1, nullptr), hflag_d((size_t) n_stages - 1, nullptr);
            if (overlap)
                for (size_t i = 0; i < hflag_h.size(); ++i) {
                    if (cudaHostAlloc((void**) &hflag_h[i], 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                        cudaHostGetDevicePointer((void**) &hflag_d[i], hflag_h[i], 0) != cudaSuccess) {
                        std::fprintf(stderr, "hero serve: the layer-split hand-off flag allocation failed\n");
                        return 1;
                    }
                    std::memset(hflag_h[i], 0, 64);
                }
            split_drive.base = &drive;
            split_drive.n = n_stages;
            for (int st = 0; st < n_stages; ++st) {
                stage_ver(st).set_stage(st == 0 ? 0 : split_at[(size_t) st - 1], st + 1 < n_stages ? split_at[(size_t) st] : -1,
                                        st == 0 ? nullptr : hand[(size_t) st - 1], st + 1 < n_stages ? hand[(size_t) st] : nullptr);
                if (hrows > hero::kernels::kVerifyMaxT) stage_ver(st).set_handoff_rows(hrows);
                if (overlap)
                    stage_ver(st).set_handoff_flags(st == 0 ? nullptr : hflag_h[(size_t) st - 1],
                                                    st == 0 ? nullptr : hflag_d[(size_t) st - 1],
                                                    st + 1 < n_stages ? hflag_h[(size_t) st] : nullptr,
                                                    st + 1 < n_stages ? hflag_d[(size_t) st] : nullptr);
                split_drive.end[st] = st + 1 < n_stages ? split_at[(size_t) st] : g.n_layers;
                split_drive.cache_base[st] = drive.d.cache_base;
                split_drive.cache_slot_off[st] = drive.d.cache_slot_off;
                split_drive.pcie_num[st] = fulcrum::share_units(o.pcie_frac);
            }
            for (int st = 1; st < n_stages; ++st) {
                bool ok_s = false;
                if (split_same) {
                    ok_s = ver_same.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, std::max(o.spec, std::min(o.batch, (int) hero::kernels::kVerifyMaxT)), err);
                } else {
                    GpuStage& gs = *stages[(size_t) st - 1];
                    const hero::core::OnDevice on(gs.dev);
                    hero::core::VerifyHits vs;
                    vs.d_res = gs.d_res;
                    vs.h_res = host_res.empty() ? nullptr : host_res.data();
                    vs.cache_base = gs.cache.device_slot(0);
                    vs.blob = thits.blob;
                    vs.slot_off = gs.cache.slot_offsets();
                    vs.n_slots = gs.cache.slots();
                    gs.ver.set_remote_expert_opt(remote_opt.get());

                    if (batch_mtp) gs.ver.set_batch_graph_limit(64);

                    ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, batch_max_t(), err);
                    split_drive.cache_base[st] = gs.cache.device_slot(0);
                    split_drive.cache_slot_off[st] = gs.cache.slot_offsets();
                    split_drive.pcie_num[st] = fulcrum::share_units(gs.pcie_frac);
                }
                if (!ok_s) {
                    std::fprintf(stderr, "hero serve: layer split, stage %d: %s\n", st + 1, err.c_str());
                    return 1;
                }
            }
            for (int st = 0; st + 1 < n_stages; ++st) stage_ver(st).set_next(&stage_ver(st + 1), &split_drive);
            std::string plan_s = "0-" + std::to_string(split_at[0] - 1) + " (CUDA0)";
            for (int st = 1; st < n_stages; ++st)
                plan_s += ", " + std::to_string(split_at[(size_t) st - 1]) + "-" + std::to_string(split_drive.end[st] - 1) +
                          " (CUDA" + std::to_string(split_same ? 0 : stages[(size_t) st - 1]->dev) + ")";
            std::fprintf(stderr, "hero serve: layer split: layers %s, one hand-off per window%s\n", plan_s.c_str(),
                         overlap ? " (overlapped: HERO_SPLIT_OVERLAP=1)" : "");
        }

        float* pl_mtp_R = nullptr;
        if (pipe) {
            const size_t hb = (size_t) hero::kernels::kVerifyMaxT *
                              (size_t) hero::core::Verifier::handoff_floats(g) * sizeof(float);
            std::vector<float*> hand_b((size_t) n_stages - 1, nullptr);
            for (float*& h : hand_b) {
                float* hh = nullptr;
                if (cudaHostAlloc((void**) &hh, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: --pipeline-windows: the second hand-off allocation failed\n");
                    return 1;
                }
                std::memset(hh, 0, hb);
            }
            ver_b.set_stage(0, split_at[0], nullptr, hand_b[0]);
            for (int st = 1; st < n_stages; ++st) {
                GpuStage& gs = *stages[(size_t) st - 1];
                const bool last = st + 1 == n_stages;
                gs.ver_b.set_stage(split_at[(size_t) st - 1], last ? -1 : split_at[(size_t) st], hand_b[(size_t) st - 1],
                                   last ? nullptr : hand_b[(size_t) st]);
                const hero::core::OnDevice on(gs.dev);
                hero::core::VerifyHits vs;
                vs.d_res = gs.d_res;
                vs.h_res = host_res.empty() ? nullptr : host_res.data();
                vs.cache_base = gs.cache.device_slot(0);
                vs.blob = thits.blob;
                vs.slot_off = gs.cache.slot_offsets();
                vs.n_slots = gs.cache.slots();
                if (!gs.ver_b.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr, o.spec, err)) {
                    std::fprintf(stderr, "hero serve: --pipeline-windows: the second verifier on CUDA%d (stage %d): %s "
                                         "(raise --vram-reserve-mib by ~200, or --pipeline-windows 0)\n",
                                 gs.dev, st + 1, err.c_str());
                    return 1;
                }
                if (last && !mtp_first && cudaMalloc((void**) &pl_mtp_R, (size_t) hero::kernels::kVerifyMaxT * (size_t) (g.hc * g.n_embd) *
                                                               sizeof(float)) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: --pipeline-windows: the drafter's row buffer does not fit\n");
                    return 1;
                }
            }
            if (mtp_first) {
                const hero::core::OnDevice on_m(mtp.device());
                if (cudaMalloc((void**) &pl_mtp_R, (size_t) hero::kernels::kVerifyMaxT * (size_t) (g.hc * g.n_embd) *
                                                       sizeof(float)) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: --pipeline-windows: the drafter's row buffer does not fit\n");
                    return 1;
                }
            }
            if (!ver_b.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.spec, err)) {
                std::fprintf(stderr, "hero serve: --pipeline-windows: the second verifier on CUDA0 (the first card): "
                                     "%s (raise --vram-reserve-mib by ~200, or --pipeline-windows 0)\n", err.c_str());
                return 1;
            }

            for (int st = 0; st + 1 < n_stages; ++st) stage_ver_p(st, 1).set_next(&stage_ver_p(st + 1, 1), &split_drive_b);
        }
        ver.set_remote_expert_opt(remote_opt.get());
        if (n_stages == 1) bind_scheduler(ver, drive.d.pcie_model);
        if (batch_mtp) ver.set_batch_graph_limit(64);
        if (!ver.init(wt, g, ss, vh, native_head.loaded() || prefill_head_alias_bound ? &native_head : nullptr,
                      batch_max_t(), err) ||
            (use_mtp && !prefill_head_alias_bound && !mtp.bind(last_st && !mtp_first ? last_st->wt : wt, last_st ? &last_st->head : &native_head,
                                  pipe ? pl_mtp_R : ver.final_R_all(), err))) {
            std::fprintf(stderr, "hero serve: %s\n", err.c_str());
            return 1;
        }
        if (prefill_head_alias_bound) mtp.set_window_R(ver.final_R_all());
        if (pipe) mtp.set_source_R(ver.final_R_all());
        auto free_slot_mtp_rows = [](float* p) { if (p != nullptr) (void) cudaFree(p); };
        std::vector<std::unique_ptr<float, decltype(free_slot_mtp_rows)>> slot_mtp_rows;
        if (batch_mtp) {

            const hero::core::OnDevice on_slot_mtp(mtp.device());
            for (int b = 0; b < o.batch; ++b) {
                float* r = nullptr;
                const size_t bytes = (size_t) o.spec * (size_t) g.hc * (size_t) g.n_embd * sizeof(float);
                if (cudaMalloc((void**) &r, bytes) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: batch MTP slot %d residual buffer does not fit%s\n",
                                 b, vram_free_note().c_str());
                    return 1;
                }
                slot_mtp_rows.emplace_back(r, free_slot_mtp_rows);
                if (!slot_mtp[(size_t) b]->bind(last_st ? last_st->wt : wt, last_st ? &last_st->head : &native_head, r, err,
                                                &mtp) ||
                    (piped_mtp && !slot_mtp[(size_t) b]->prepare_chain(err))) {
                    std::fprintf(stderr, "hero serve: batch MTP slot %d: %s%s\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }
            }
        }

        if (o.batch > 0) {
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                std::vector<hero::core::SessionState*> ptrs;
                for (auto& u : bslot_ss[k]) ptrs.push_back(u.get());
                hero::core::Verifier& vk = k == 0 ? ver : stages[k - 1]->ver;
                const hero::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                if (!vk.init_slots(ptrs, err)) {
                    std::fprintf(stderr, "hero serve: --batch, stage %zu: %s\n", k + 1, err.c_str());
                    return 1;
                }

                if (piped_mtp && bslot_ss.size() > 1 &&
                    !vk.init_deferred_commit(std::max<int>(hero::kernels::kVerifyMaxT, (1 + pm_drafts) * o.batch), err)) {
                    std::fprintf(stderr, "hero serve: HERO_PIPED_MTP, stage %zu: %s\n", k + 1, err.c_str());
                    return 1;
                }
            }
        }
        for (int st = 0; st < n_stages && n_stages > 1; ++st) {
            split_drive.plan[st] = stage_ver(st).plan_sink();
            if (st > 0) {
                stage_ver(st).set_split(o.spec_split);
                stage_ver(st).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            }
        }
        if (pipe) {
            split_drive_b = split_drive;
            for (int st = 0; st < n_stages; ++st) {
                split_drive_b.plan[st] = stage_ver_p(st, 1).plan_sink();
                stage_ver_p(st, 1).set_split(o.spec_split);
                stage_ver_p(st, 1).set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
            }
        }

        const hero::core::PoolMultiFn win_pool_fn = n_stages > 1 ? &drive_pool_split : &drive_pool_multi;
        const hero::core::PoolMultiFn invariant_win_pool_fn = n_stages > 1 ? &drive_pool_split_invariant : &drive_pool_multi_invariant;
        void* const win_pool_user = n_stages > 1 ? (void*) &split_drive : (void*) &drive;
        mem_mark("the verifier and the drafter's binding");
        ver.set_split(o.spec_split);

        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);

        struct PlSnap {
            int dev = 0;
            size_t bytes = 0;
            void* state = nullptr;
            float* buf[2] = {nullptr, nullptr};
            cudaStream_t side = nullptr;
            cudaEvent_t pre[2] = {nullptr, nullptr}, ev[2] = {nullptr, nullptr};
        };
        const int pl_nf = pipe ? n_stages - 1 : 0;
        std::vector<PlSnap> pl_snaps((size_t) pl_nf);
        bool pl_snap_ok = false, pl_snap_overlap = false;
        if (pipe && o.pipeline_windows >= 2) {
            pl_snap_ok = true;
            pl_snap_overlap = [] { const char* v = pipe_dbg_env("HERO_PIPELINE_SNAP_OVERLAP"); return v == nullptr || std::atoi(v) != 0; }();
            for (int st = 0; st < pl_nf && pl_snap_ok; ++st) {
                PlSnap& sn = pl_snaps[(size_t) st];
                hero::core::SessionState& sst = st == 0 ? ss : stages[(size_t) st - 1]->ss;
                sn.dev = stage_ver_p(st, 0).device();
                sn.bytes = gdn_snapshot_bytes(sst);
                sn.state = (void*) sst.gdn_state;
                const hero::core::OnDevice on(sn.dev);
                if (cudaMalloc((void**) &sn.buf[0], sn.bytes) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: --pipeline-windows 2: the GDN snapshot of stage %d (%.1f MiB) does "
                                         "not fit; the decode stays serial\n", st + 1, (double) sn.bytes / 1048576.0);
                    cudaGetLastError();
                    sn.buf[0] = nullptr;
                    pl_snap_ok = false;
                    break;
                }
                if (pl_snap_overlap) {
                    bool ok_s = cudaMalloc((void**) &sn.buf[1], sn.bytes) == cudaSuccess &&
                                cudaStreamCreateWithFlags(&sn.side, cudaStreamNonBlocking) == cudaSuccess;
                    for (int i = 0; i < 2 && ok_s; ++i)
                        ok_s = cudaEventCreateWithFlags(&sn.pre[i], cudaEventDisableTiming) == cudaSuccess &&
                               cudaEventCreateWithFlags(&sn.ev[i], cudaEventDisableTiming) == cudaSuccess;
                    if (!ok_s) {
                        cudaGetLastError();
                        pl_snap_overlap = false;
                    }
                }
            }
        }
        if (pipe)
            std::fprintf(stderr, "hero serve: --pipeline-windows %d: two verifiers per stage, %d stages overlap across "
                                 "windows%s\n", o.pipeline_windows, n_stages,
                         !pl_snap_ok ? "" : pl_snap_overlap ? " (decode too; the GDN snapshots beside the window)"
                                                            : " (decode too; the GDN snapshot on the critical path)");

        hero::core::Verifier* PV[2][2] = {{&ver, &ver_b}, {pipe ? &stages.back()->ver : nullptr, pipe ? &stages.back()->ver_b : nullptr}};
        SplitDrive* PSD[2] = {&split_drive, &split_drive_b};
        cudaEvent_t pl_mtp_ev[2] = {nullptr, nullptr};
        bool pl_mtp_live[2] = {false, false};
        bool pl_prepared = false;

        auto pl_prepare = [&](std::string& e) -> bool {
            if (pl_prepared) return true;
            for (int st = 0; st < n_stages; ++st)
                for (int par = 0; par < 2; ++par) {
                    hero::core::Verifier& v = stage_ver_p(st, par);
                    const hero::core::OnDevice on(v.device());
                    if (!v.capture_all(e)) return false;
                }
            if (!mtp.prepare_prefill(e)) return false;
            if (o.pipeline_windows >= 2 && pl_snap_ok && !mtp.prepare_chain(e)) return false;
            const hero::core::OnDevice on(mtp.device());
            for (cudaEvent_t& ev : pl_mtp_ev)
                if (ev == nullptr && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    e = "pipeline: event creation failed";
                    return false;
                }
            pl_prepared = true;
            return true;
        };

        auto pl_drain = [&]() {
            std::string e2;
            for (int round = 0; round < 10000000; ++round) {
                bool any = false;
                for (int st = 0; st < n_stages && pipe; ++st)
                    for (int par = 0; par < 2; ++par) {
                        hero::core::Verifier& v = stage_ver_p(st, par);
                        if (!v.in_flight()) continue;
                        any = true;
                        if (v.service(&drive_pool_split, PSD[par], e2) < 0) return;
                        if (v.done(e2)) v.pl_finish(nullptr, e2);
                        else if (!e2.empty()) return;
                    }
                if (!any) break;
            }
            for (int st = 0; st < n_stages && pipe; ++st) {
                const hero::core::OnDevice on(stage_ver_p(st, 0).device());
                cudaStreamSynchronize(stage_ver_p(st, 0).stream());
            }
            const hero::core::OnDevice on(mtp.device());
            cudaStreamSynchronize(mtp.stream());
        };
        std::vector<int64_t> cur;

        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs, req_imgs;
        bool live_ok = false;

        bool nan_flush = false;

        bool nf_prompt_windows = false, short_read_off_once = false;
        std::vector<ConvCheckpoint> checks;

        hero::prefill::KvaFloorRegistry kva_floors;

        CheckpointPool ckpt_pool(ckpt_pool_env() || slot_ckpt_move_env(), ckpt_pool_cap_env());
        uint64_t check_clock = 0;
        int64_t tail_ckpt_len = -1;

        ConvCheckpoint::PromptPlan seg_plan;
        bool cvec_cached = true;

        if (o.conversation_cache_mib < 0) {
            if (o.serve && o.prompt_cache > 0 && o.conversation_cache_slots > 0) {
                o.conversation_cache_mib = hero::core::auto_conversation_cache_mib(hero::core::available_host_bytes(),
                                                                                    o.conversation_cache_min_free_mib);
                if (o.conversation_cache_mib > 0)
                    std::fprintf(stderr, "hero serve: conversation cache sized from the free RAM: %lld MiB for up to %d parked "
                                         "conversations, so an agent's next turn reuses its prompt (--conversation-cache-mib N sets it, 0 turns it off)\n",
                                 (long long) o.conversation_cache_mib, o.conversation_cache_slots);
                else
                    std::fprintf(stderr, "hero serve: conversation cache off: not enough free RAM to park conversations "
                                         "(--conversation-cache-mib N asks for one anyway)\n");
            } else {
                o.conversation_cache_mib = 0;
            }
        }
        hero::core::ConversationCache conversations(
            o.prompt_cache > 0 ? (size_t) o.conversation_cache_mib * 1024 * 1024 : 0,
            (size_t) o.conversation_cache_slots, o.conversation_cache_min_tokens);

        std::optional<uint64_t> model_fp, config_fp;
        auto session_identity = [&](hero::core::SessionFileIdentity& id, std::string& e,
                                    const std::function<void()>& next_file) -> bool {
            if (!model_fp) {

                hero::core::SessionInputs in;
                in.native_shards = o.native_shards;
                in.native_dense = o.native_dense_gguf;
                in.native_head = o.native_head_shards;
                in.embedding = o.embd_gguf;
                in.ple = o.ple_gguf;
                in.pack = o.pack;
                in.mtp = o.mtp.empty() ? std::string() : o.mtp + "/dense.bin";
                if (srcp != nullptr) in.experts = srcp->model_inputs();
                std::vector<hero::core::SessionModelFile> files = hero::core::session_model_inputs(in);

                if (!o.pack.empty()) {
                    for (const char* n : {"index.txt", "dense.bin"}) files.push_back({std::string("pack ") + n, o.pack + "/" + n});
                    for (const char* n : {"embd.bin", "extra.bin", "manifest.json"})
                        files.push_back({std::string("pack ") + n, o.pack + "/" + n, true});
                    if (srcp == nullptr) files.push_back({"pack experts.bin", o.pack + "/experts.bin", true});
                }
                if (!o.mtp.empty()) {
                    for (const char* n : {"dense.txt", "experts.bin"}) files.push_back({std::string("mtp ") + n, o.mtp + "/" + n});
                    files.push_back({"mtp draft_vocab.bin", o.mtp + "/draft_vocab.bin", true});
                }
                uint64_t fp = 0;

                if (next_file) next_file();
                if (!hero::core::session_model_fingerprint(files, fp, e, next_file))
                    return false;
                model_fp = fp;
            }
            if (!config_fp) {
                hero::core::SessionConfig c;
                c.engine_version = HERO_VERSION;
#if defined(HERO_USE_HIP)
                c.backend = "hip";
#else
                c.backend = "cuda";
#endif
                c.kv = o.kv;
                c.max_context = o.max_context;
                c.kv_resident = o.kv_resident;
                c.mtp_window = o.mtp.empty() ? -1 : o.mtp_window;
                const char* rot = std::getenv("HERO_KV_ROT");
                c.kv_rot = rot != nullptr && rot[0] == '1';
                c.rope = {(int64_t) rope_cfg.type, rope_cfg.freq_base, rope_cfg.factor, rope_cfg.freq_scale(),
                          rope_cfg.orig_ctx, rope_cfg.ext_factor, rope_cfg.attn_factor, rope_cfg.beta_fast,
                          rope_cfg.beta_slow};
                c.cvec = cvec_digest;
                c.switches = {
                    {"no_ple", o.no_ple}, {"native_bf16", o.native_bf16}, {"native_bf16_extra", o.native_bf16_extra},
                    {"native_ple_key", o.native_ple_key}, {"native_moe_combine", o.native_moe_combine},
                    {"native_gdn", o.native_gdn}, {"native_flash_attn_short", o.native_flash_attn_short},
                    {"native_qsa_indexer", o.native_qsa_indexer}, {"native_qsa", o.native_qsa},
                    {"native_rope", o.native_rope}, {"native_ple_postops", o.native_ple_postops},
                    {"native_router", o.native_router}, {"cpu_oracle_q8_0", o.cpu_oracle_q8_0},
                    {"gr_fp32_activations", o.gr_fp32_activations}, {"gr_native_mmvf", o.gr_native_mmvf},
                    {"native_preset", !o.native_preset.empty()}, {"shared_late", o.shared_late},
                    {"keep_canonical", o.keep_canonical}, {"no_fused_gr", o.no_fused_gr},
                    {"no_fast_attn", o.no_fast_attn}, {"no_fused_gdn", o.no_fused_gdn},
                    {"no_fast_select", o.no_fast_select}, {"vision", o.vision}};
                config_fp = hero::core::session_config_fingerprint(c);
            }
            id.model = *model_fp;
            id.config = *config_fp;
            return true;
        };

        struct ParkSource {
            const std::vector<int32_t>& ids;
            const std::vector<ImgKey>& imgs;
            std::vector<ConvCheckpoint>& checks;
            bool cvec;
            hero::core::SessionState& session;
            std::vector<hero::core::SessionState*> stage_sessions;
            const hero::core::QsaState* draft0;
            const hero::core::QsaState* draft_last;
            bool with_reuse;
            std::string what;
        };

        std::function<bool(const ConvCheckpoint&)> park_drops;
        std::future<void> pool_refill;

        auto pool_topup = [&] {
            if (ckpt_pool_ready_env() == 0 || !ckpt_pool.on() || !stages.empty()) return;
            const ConvStateSizes pool_z = conv_state_sizes(g, ss);
            if (pool_z.gdn == 0) return;
            if (pool_refill.valid() && pool_refill.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
            const size_t have = ckpt_pool.held();
            if (have >= ckpt_pool_ready_env()) return;
            pool_refill = std::async(std::launch::async, [&ckpt_pool, want = ckpt_pool_ready_env() - have, z = pool_z,
                                                          layers = (size_t) std::max<int64_t>(ss.qsa_alloc, 0),
                                                          ple = ss.ple_hist != nullptr] {
                StageThreads::spread_current_thread();
                for (size_t k = 0; k < want; ++k) {
                    ConvCheckpoint c;
                    c.gdn.resize(z.gdn); c.ple.resize(ple ? z.ple : 0); c.tails.resize(layers * z.tail);
                    c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
                    ckpt_pool.give(std::move(c));
                }
            });
        };
        pool_topup();
        auto park_source = [&](const ParkSource& src, size_t held) -> bool {

            struct ParkStage {
                ParkStage() { hero::core::progress_at("request: parking the previous conversation"); }
                ~ParkStage() { hero::core::progress_at("request"); hero::core::progress_beat(); }
            } park_stage;

            if (!conversations.wants((int64_t) src.ids.size())) {
                std::fprintf(stderr, "hero serve: conversation cache: skip parking (%zu tokens, below the %lld "
                                     "minimum; parked=%zu)\n",
                             src.ids.size(), (long long) o.conversation_cache_min_tokens, conversations.size());
                return true;
            }

            if (const size_t dropped = conversations.drop_superseded(src.ids, src.imgs, src.checks, src.cvec))
                std::fprintf(stderr, "hero serve: conversation cache: dropped %zu superseded cop%s of this "
                             "conversation; parked=%zu\n", dropped, dropped == 1 ? "y" : "ies", conversations.size());

            const size_t n_st = stages.size();

            const hero::core::QsaState* draft0 = src.draft0;
            auto draft_of = [&](size_t k) -> const hero::core::QsaState* { return k + 1 == n_st ? src.draft_last : nullptr; };
            std::vector<ConvCheckpoint>& checks = src.checks;
            hero::core::ConversationCheckpointSplit cs;
            if (n_st > 0) cs = hero::core::conversation_checkpoints_split(std::move(checks), n_st);
            struct MergeBack {
                hero::core::ConversationCheckpointSplit& cs; std::vector<ConvCheckpoint>& checks; bool on;
                ~MergeBack() { if (on && !hero::core::conversation_checkpoints_merge(std::move(cs), checks)) checks.clear(); }
            } merge_back{cs, checks, n_st > 0};
            const hero::core::ConversationView view{src.ids, src.imgs, n_st > 0 ? cs.stage0 : checks, src.cvec};
            const int64_t retained_n = src.with_reuse ? conversations.retained_tokens() : 0;

            auto reuse = src.with_reuse ? conversations.take_reuse_for(src.ids)
                                        : hero::core::ConversationKvReuse{};
            if (retained_n > 0 && reuse.unchanged_tokens < retained_n)
                std::fprintf(stderr, "hero serve: conversation cache: retained K/V reused for %lld of its %lld tokens "
                                     "(the rest is not this conversation's)\n", (long long) reuse.unchanged_tokens,
                             (long long) retained_n);
            std::vector<hero::core::ConversationKvReuse> stage_reuse = std::move(reuse.stages);
            stage_reuse.resize(n_st);
            reuse.stages.clear();

            size_t stage_estimate = 0, stage_retained = 0;
            for (size_t k = 0; k < n_st; ++k) {
                auto& st = stages[k];
                const hero::core::OnDevice on(st->dev);
                const hero::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
                size_t b = 0;
                if (!hero::core::conversation_snapshot_bytes(view_k, *src.stage_sessions[k], g, draft_of(k), b, err)) {
                    std::fprintf(stderr, "hero serve: conversation cache: skip parking (stage CUDA%d: %s)\n",
                                 st->dev, err.c_str());
                    err.clear();
                    return true;
                }
                if (!stage_reuse[k].kv.empty()) {
                    size_t r = 0;
                    if (hero::core::conversation_snapshot_capture_bytes(stage_reuse[k], view_k, *src.stage_sessions[k], g,
                                                                          draft_of(k), r, err)) {
                        b = r;
                        stage_retained += stage_reuse[k].bytes();
                    } else {
                        stage_reuse[k] = {};
                        err.clear();
                    }
                }
                stage_estimate += b;
            }
            size_t estimate = 0;
            if (!hero::core::conversation_snapshot_bytes(view, src.session, g, draft0, estimate, err)) {
                std::fprintf(stderr, "hero serve: conversation cache: skip parking (%s)\n", err.c_str());
                err.clear();
                return true;
            }
            const size_t fresh_estimate = estimate;
            if (!reuse.kv.empty() && !hero::core::conversation_snapshot_capture_bytes(
                    reuse, view, src.session, g, draft0, estimate, err)) {
                reuse = {};
                estimate = fresh_estimate;
                err.clear();
            }
            estimate += stage_estimate;

            if (!conversations.make_room(estimate, held)) {
                std::fprintf(stderr, "hero serve: conversation cache: skip parking (snapshot %zu MiB exceeds available budget)\n",
                             estimate >> 20);
                return true;
            }
            const auto t0 = Clock::now();
            try {
                const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib * 1024 * 1024;
                const size_t retained = reuse.bytes() + stage_retained;
                const size_t additional = estimate > retained ? estimate - retained : 0;

                size_t evicted = 0;
                std::optional<hero::core::HostMemoryReading> mem;
                auto admit = [&] {
                    mem = hero::core::sample_host_memory();
                    return hero::core::conversation_memory_admit(
                        mem ? std::optional<uint64_t>(mem->available) : std::nullopt, additional, floor);
                };
                while (!admit() && conversations.size() > 0 && evicted < conversations.slots() &&
                       conversations.evict_oldest())
                    ++evicted;
                if (!admit()) {
                    std::fprintf(stderr, "hero serve: conversation cache: skip parking (physical RAM admission; need %zu MiB plus %lld MiB floor, %s; evicted %zu, %zu still parked)\n",
                                 additional >> 20, (long long) o.conversation_cache_min_free_mib, ram_note(mem).c_str(),
                                 evicted, conversations.size());
                    return true;
                }
                if (evicted)
                    std::fprintf(stderr, "hero serve: conversation cache: evicted %zu parked conversation%s to admit this snapshot (%zu MiB plus %lld MiB floor)\n",
                                 evicted, evicted == 1 ? "" : "s", additional >> 20,
                                 (long long) o.conversation_cache_min_free_mib);
                hero::core::SavedConversation image;
                size_t reused_bytes = 0;

                std::vector<ConvCheckpoint> storage;
                if (ckpt_pool.on() && n_st == 0)
                    for (size_t k = 0; k <= view.checkpoints.size(); ++k) {
                        ConvCheckpoint c = ckpt_pool.take();
                        if (c.gdn.empty()) break;
                        storage.push_back(std::move(c));
                    }
                std::vector<ConvCheckpoint> moved;
                if (park_drops && n_st == 0 && src.with_reuse) {
                    size_t w = 0;
                    for (size_t i = 0; i < checks.size(); ++i) {
                        if (park_drops(static_cast<const ConvCheckpoint&>(checks[i]))) { moved.push_back(std::move(checks[i])); continue; }
                        if (w != i) checks[w] = std::move(checks[i]);
                        ++w;
                    }
                    checks.erase(checks.begin() + (std::ptrdiff_t) w, checks.end());
                }
                const bool saved = hero::core::conversation_snapshot_save(image, view, src.session, g, draft0, err,
                        std::move(reuse), &reused_bytes, storage.empty() ? nullptr : &storage,
                        moved.empty() ? nullptr : &moved);
                for (ConvCheckpoint& c : storage) ckpt_pool.give(std::move(c));
                if (!saved) return false;
                pool_topup();
                for (size_t k = 0; k < n_st; ++k) {
                    auto& st = stages[k];
                    const hero::core::OnDevice on(st->dev);
                    if (cudaDeviceSynchronize() != cudaSuccess) { err = "stage sync failed"; return false; }
                    const hero::core::ConversationView view_k{src.ids, src.imgs, cs.parts[k], src.cvec};
                    hero::core::SavedConversation part;
                    if (!hero::core::conversation_snapshot_save(part, view_k, *src.stage_sessions[k], g, draft_of(k), err,
                            std::move(stage_reuse[k]), &reused_bytes))
                        return false;
                    image.stage_images.push_back(std::move(part));
                }
                const auto mem_after = hero::core::sample_host_memory();
                if (!hero::core::conversation_memory_admit(
                        mem_after ? std::optional<uint64_t>(mem_after->available) : std::nullopt, 0, floor)) {
                    std::fprintf(stderr, "hero serve: conversation cache: skip parking (RAM floor after capture: %lld MiB needed, %s)\n",
                                 (long long) o.conversation_cache_min_free_mib, ram_note(mem_after).c_str());
                    return true;
                }
                const size_t snapshot_bytes = image.bytes();
                const bool stored = conversations.put(std::move(image), held);
                std::fprintf(stderr, "hero serve: conversation cache: %s %zu tokens%s in %.1f ms; parked=%zu bytes=%zu evictions=%zu snapshot_bytes=%zu reused_kv_bytes=%zu\n",
                             stored ? "parked" : "skipped", src.ids.size(), src.what.c_str(),
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                             conversations.size(), conversations.bytes(), conversations.evictions(), snapshot_bytes, reused_bytes);
            } catch (const std::bad_alloc&) {

                std::fprintf(stderr, "hero serve: conversation cache: allocation failed; skip parking\n");
            }
            return true;
        };
        auto park_current_body = [&](size_t held) -> bool {
            if (!conversations.enabled() || !live_ok || live.empty()) return true;
            const size_t n_st = stages.size();
            ParkSource src{live, live_imgs, checks, cvec_cached, ss, {},
                           (n_st > 0 && !mtp_first) || !use_mtp ? nullptr : &mtp.kv_state(),
                           use_mtp && !mtp_first && n_st > 0 ? &mtp.kv_state() : nullptr, true, ""};
            for (auto& st : stages) src.stage_sessions.push_back(&st->ss);
            return park_source(src, held);
        };

        auto park_current = [&](size_t held) -> bool {
            try { return park_current_body(held); }
            catch (const std::bad_alloc&) {
                std::fprintf(stderr, "hero serve: conversation cache: allocation failed; skip parking\n");
                return true;
            }
        };
        int64_t pp_total = 0, pp_from = 0, pp_next_check = 0;
        bool pp_tail_saved = false;

        int64_t pp_reached = 0;

        bool pp_exact = false;
        Clock::time_point pp_t0 = Clock::now();

        bool nf_hit = false;
        auto nonfinite_hit = [&](const hero::core::Verifier& v, const char* what) -> bool {
            const int row = v.nonfinite_row();
            if (row < 0) return false;
            std::fprintf(stderr, "hero serve: non-finite logits (#879) in a %s window at position %lld (row %d): its "
                                 "tokens are not emitted, the request ends (DONE nonfinite) and the next request reads "
                                 "its prompt from token 0\n", what, (long long) v.nonfinite_pos(), row);
            std::fflush(stderr);
            nf_hit = true;
            nan_flush = true;
            if (std::strcmp(what, "prompt") == 0) nf_prompt_windows = true;
            return true;
        };
        auto imgs_below = [&](const std::vector<ImgKey>& all, int64_t L) {
            std::vector<ImgKey> v;
            for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
            return v;
        };

        std::mutex part_mu;
        std::map<int64_t, std::vector<ConvCheckpoint>> part_at;
        std::vector<int64_t> part_next(stages.size() + 1, INT64_MAX);

        std::string ckpt_why;

        const bool ckpt_trace = std::getenv("HERO_TRACE") != nullptr;
        struct ReqTimes {
            int ckpts = 0;
            double sync_ms = 0.0, save_ms = 0.0, evict_ms = 0.0, read_ms = 0.0, windows_ms = 0.0;
        } req_times;
        auto gpu_sync_ok = [&]() -> bool {
            const cudaError_t e = cudaDeviceSynchronize();
            if (e == cudaSuccess) return true;
            ckpt_why = std::string(": the GPU stopped responding before it (") + cudaGetErrorString(e) +
                       ") - a GPU hang; on Windows the driver is then reset";
            return false;
        };
        StageThreads ckpt_threads;
        auto checkpoint_at = [&](int64_t L, std::vector<ConvCheckpoint>* parts = nullptr, bool as_tail = false) -> bool {
            ckpt_why.clear();
            if (o.prompt_cache <= 0 || L < 1) return true;
            for (ConvCheckpoint& c : checks)
                if ((int64_t) c.ids.size() == L) {
                    c.used = ++check_clock;
                    if (!as_tail && L == tail_ckpt_len) tail_ckpt_len = -1;
                    return true;
                }
            ConvCheckpoint c = parts == nullptr ? ckpt_pool.take() : ConvCheckpoint{};
            if (parts == nullptr) pool_topup();
            c.ids.assign(cur.begin(), cur.begin() + L);
            c.imgs = imgs_below(req_imgs, L);
            if (parts != nullptr) {
                if (parts->size() != stages.size() + 1) return false;
                c.gdn = std::move((*parts)[0].gdn);
                c.dev_tag = (*parts)[0].dev_tag;
                c.ple = std::move((*parts)[0].ple);
                c.tails = std::move((*parts)[0].tails);
                c.dead = std::move((*parts)[0].dead);
                c.block_pos = std::move((*parts)[0].block_pos);
                for (size_t i = 1; i < parts->size(); ++i) c.stage_parts.push_back(std::move((*parts)[i]));
            } else if (ckpt_pool.on() || ckpt_threads_env()) {

                const size_t n = stages.size() + 1;
                const bool reused = !c.gdn.empty();
                c.stage_parts.resize(stages.size());
                for (ConvCheckpoint& part : c.stage_parts) part.ids = c.ids;
                std::vector<char> synced(n, 0), saved(n, 0);
                std::vector<std::string> why(n);
                std::vector<double> sync_part(n, 0.0), part_ms(n, 0.0);
                std::vector<std::exception_ptr> thrown(n);
                const std::function<void(size_t)> save_part = [&](size_t k) {
                    try {
                        const Clock::time_point p0 = Clock::now();
                        const hero::core::OnDevice on(k == 0 ? -1 : stages[k - 1]->dev);
                        const cudaError_t e = cudaDeviceSynchronize();
                        if (e != cudaSuccess) {
                            why[k] = std::string(": the GPU stopped responding before it (") + cudaGetErrorString(e) +
                                     ") - a GPU hang; on Windows the driver is then reset";
                            return;
                        }
                        synced[k] = 1;
                        const Clock::time_point p1 = Clock::now();
                        saved[k] = checkpoint_save(k == 0 ? c : c.stage_parts[k - 1], k == 0 ? ss : stages[k - 1]->ss, g);
                        sync_part[k] = std::chrono::duration<double, std::milli>(p1 - p0).count();
                        part_ms[k] = std::chrono::duration<double, std::milli>(Clock::now() - p0).count();
                    } catch (...) {
                        thrown[k] = std::current_exception();
                    }
                };
                const Clock::time_point t0 = Clock::now();
                if (ckpt_threads_env()) {
                    ckpt_threads.run(n, save_part);
                } else {
                    for (size_t k = 0; k < n; ++k) {
                        save_part(k);
                        if (!synced[k] || !saved[k]) break;
                    }
                }
                for (size_t k = 0; k < n; ++k)
                    if (thrown[k]) std::rethrow_exception(thrown[k]);
                for (size_t k = 0; k < n; ++k) {
                    if (!synced[k]) { ckpt_why = why[k]; return false; }
                    if (!saved[k]) return false;
                }
                if (ckpt_trace) {
                    const double wall = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    std::string each;
                    for (size_t k = 0; k < n; ++k) {
                        char b[32];
                        std::snprintf(b, sizeof b, " %.1f", part_ms[k]);
                        each += b;
                    }
                    ++req_times.ckpts;
                    req_times.sync_ms += sync_part[0];
                    req_times.save_ms += wall - sync_part[0];
                    std::fprintf(stderr, "hero trace: checkpoint at %lld: sync %.1f ms, save %.1f ms (%zu stage(s)%s, "
                                         "each%s ms, %s)\n", (long long) L, sync_part[0], wall - sync_part[0], n,
                                 ckpt_threads_env() ? " at once" : "", each.c_str(),
                                 reused ? "into a dropped checkpoint's vectors" : "new vectors");
                }
            } else {
                Clock::time_point t0 = Clock::now();
                auto lap = [&](double& acc) {
                    if (!ckpt_trace) return;
                    const Clock::time_point t1 = Clock::now();
                    acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    t0 = t1;
                };
                double sync_ms = 0.0, save_ms = 0.0;
                if (!gpu_sync_ok()) return false;
                lap(sync_ms);
                if (!checkpoint_save(c, ss, g)) return false;
                lap(save_ms);
                for (auto& st : stages) {
                    const hero::core::OnDevice on(st->dev);
                    ConvCheckpoint part;
                    part.ids = c.ids;
                    if (!gpu_sync_ok()) return false;
                    lap(sync_ms);
                    if (!checkpoint_save(part, st->ss, g)) return false;
                    c.stage_parts.push_back(std::move(part));
                    lap(save_ms);
                }
                if (ckpt_trace) {
                    ++req_times.ckpts;
                    req_times.sync_ms += sync_ms;
                    req_times.save_ms += save_ms;
                    std::fprintf(stderr, "hero trace: checkpoint at %lld: sync %.1f ms, save %.1f ms (%zu stage(s))\n",
                                 (long long) L, sync_ms, save_ms, stages.size() + 1);
                }
            }
            c.used = ++check_clock;
            if (seg_plan.chunk > 0 && L > seg_plan.from && L < seg_plan.to) c.plan = seg_plan;
            if (as_tail) {
                const int64_t old_tail = tail_ckpt_len;
                auto old = [&](const ConvCheckpoint& k) { return old_tail >= 0 && (int64_t) k.ids.size() == old_tail; };
                if (ckpt_pool.on())
                    ckpt_pool.erase_if(checks, old);
                else
                    checks.erase(std::remove_if(checks.begin(), checks.end(), old), checks.end());
                tail_ckpt_len = L;
            } else if (L == tail_ckpt_len) {
                tail_ckpt_len = -1;
            }
            checks.push_back(std::move(c));
            const Clock::time_point te0 = Clock::now();
            const size_t before_evict = checks.size();
            while ((int) checks.size() > o.prompt_cache) {
                std::vector<uint64_t> stamps;
                std::vector<char> is_tail;
                stamps.reserve(checks.size());
                for (const ConvCheckpoint& k : checks) {
                    stamps.push_back(k.used);
                    is_tail.push_back(tail_ckpt_len >= 0 && (int64_t) k.ids.size() == tail_ckpt_len);
                }

                std::unique_ptr<bool[]> tail_flags(new bool[is_tail.size()]);
                for (size_t i = 0; i < is_tail.size(); ++i) tail_flags[i] = is_tail[i] != 0;

                std::unique_ptr<bool[]> pin_flags;
                for (const ConvCheckpoint& k : checks)
                    if (k.pinned) {
                        pin_flags.reset(new bool[checks.size()]);
                        for (size_t i = 0; i < checks.size(); ++i) pin_flags[i] = checks[i].pinned;
                        break;
                    }
                std::vector<int64_t> lens;
                for (const ConvCheckpoint& k : checks) lens.push_back((int64_t) k.ids.size());
                const size_t victim = o.prompt_cache_spread
                    ? hero::program::conv_cache::spread_victim(lens.data(), stamps.data(), stamps.size(),
                                                                 o.prompt_cache, tail_flags.get(), pin_flags.get())
                    : hero::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache,
                                                                   tail_flags.get(), pin_flags.get());
                ckpt_pool.give(std::move(checks[victim]));
                checks.erase(checks.begin() + (std::ptrdiff_t) victim);
            }
            if (ckpt_trace && checks.size() < before_evict) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - te0).count();
                req_times.evict_ms += ms;
                std::fprintf(stderr, "hero trace: checkpoint at %lld: %zu evicted in %.1f ms\n", (long long) L,
                             before_evict - checks.size(), ms);
            }
            return true;
        };

        static const bool split_mtp_batch = hero::program::draft_kv::split_env_on(std::getenv("HERO_SPLIT_MTP_BATCH"));
        sp.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {

            if (use_mtp && mtp.cell_floor_enabled() && sp.kva_floor() > mtp.cell_floor()) mtp.set_cell_floor(sp.kva_floor());
            std::vector<int32_t> nxt((size_t) T);
            for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) cur[(size_t) (p0 + t + 1)];

            bool batched = false;
            const hero::program::draft_kv::Plan dkv = hero::program::draft_kv::plan(
                use_mtp, multi_gpu, split_mtp_batch && !mtp_first, hero::core::native_embed() != nullptr);
            if (dkv.try_batched || dkv.why != nullptr) {
                hero::prefill::Prefill& dsp = multi_gpu ? stages.back()->sp : sp;
                const char* why = dkv.why;
                if (dkv.try_batched) batched = dsp.draft_kv(mtp, R_rows, nxt.data(), T, p0, e, &why);
                if (multi_gpu) {
                    static bool said = false;
                    if (!said && (batched || (e.empty() && why != nullptr))) {
                        said = true;
                        if (batched)
                            std::fprintf(stderr, "hero serve: draft layer prompt K/V batched on CUDA%d (E-9 on the layer "
                                                 "split, K/V mode %d)\n", stages.back()->dev, mtp.kv_state().kv_mode);
                        else
                            std::fprintf(stderr, "hero serve: HERO_SPLIT_MTP_BATCH=1 declined, the drafter's own pass "
                                                 "runs: %s\n", why);
                    }
                }
            }
            if (!e.empty() || (use_mtp && !batched && !mtp.prefill(R_rows, nxt.data(), T, p0, e))) return false;
            if (use_mtp && std::getenv("HERO_SNAPSHOT_VERIFY") != nullptr)
                std::fprintf(stderr, "hero serve: DRAFT_PREFILL path=%s mode=%d cells=%lld\n",
                             batched ? "batched" : "token", mtp.kv_state().kv_mode, (long long) T);

            const int64_t done = p0 + T;
            pp_reached = done;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) pp_total, ms,
                        ms > 0.0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
            hero::core::progress_at("reading the prompt (batched), done up to token", done);
            hero::core::progress_beat();
            std::fflush(stdout);

            const bool periodic_checkpoint = o.prompt_cache_every > 0 && done >= pp_next_check && !sp.layer_major_mid();

            const bool tail_checkpoint = o.prompt_cache_tail && o.prompt_cache > 0 && o.prompt_cache_every > 0 &&
                !multi_gpu && !pp_tail_saved && pp_total - done > std::max<int64_t>(1, o.short_read) &&
                pp_total - done <= T &&
                !sp.layer_major_mid();
            if (periodic_checkpoint || tail_checkpoint) {
                bool saved = false;
                if (multi_gpu) {
                    std::vector<ConvCheckpoint> parts;
                    {
                        std::lock_guard<std::mutex> lk(part_mu);
                        auto it = part_at.find(done);
                        if (it != part_at.end()) parts = std::move(it->second);
                        part_at.erase(part_at.begin(), part_at.upper_bound(done));
                    }
                    bool complete = parts.size() == stages.size() + 1;
                    for (const ConvCheckpoint& k : parts) complete = complete && !k.gdn.empty();
                    saved = !complete || checkpoint_at(done, &parts);
                } else {
                    saved = checkpoint_at(done, nullptr, tail_checkpoint && !periodic_checkpoint);
                }
                if (!saved) {

                    if (!ckpt_why.empty() || !checkpoint_failure_is_survivable()) {
                        e = "saving a conversation checkpoint failed" + ckpt_why;
                        return false;
                    }
                    std::fprintf(stderr, "hero serve: checkpoint at %lld skipped: its state could not be copied out (see "
                                         "above); the request goes on without it\n", (long long) done);
                }
                if (periodic_checkpoint) pp_next_check = done + o.prompt_cache_every;
                if (tail_checkpoint) pp_tail_saved = true;
            }
            return true;
        };
        if (multi_gpu) {
            stages.back()->sp.on_chunk = std::move(sp.on_chunk);
            sp.on_chunk = nullptr;
            for (size_t i = 0; i <= stages.size(); ++i) {
                hero::prefill::Prefill& stage_sp = i == 0 ? sp : stages[i - 1]->sp;
                hero::core::SessionState& stage_ss = i == 0 ? ss : stages[i - 1]->ss;
                stage_sp.on_stage_chunk = [&, i](int64_t done, std::string& e) -> bool {
                    if (o.prompt_cache <= 0 || o.prompt_cache_every <= 0 || done < part_next[i]) return true;
                    part_next[i] = done + o.prompt_cache_every;
                    ConvCheckpoint part;
                    part.ids.assign(cur.begin(), cur.begin() + done);
                    if (!checkpoint_save(part, stage_ss, g)) {

                        if (!checkpoint_failure_is_survivable()) { e = "saving a checkpoint part failed"; return false; }
                        std::fprintf(stderr, "hero serve: checkpoint at %lld skipped: stage %zu's state could not be copied "
                                             "out (see above); the request goes on without it\n", (long long) done, i);
                        std::lock_guard<std::mutex> lk(part_mu);
                        part_at[done].resize(stages.size() + 1);
                        return true;
                    }
                    std::lock_guard<std::mutex> lk(part_mu);
                    auto& v = part_at[done];
                    v.resize(stages.size() + 1);
                    v[i] = std::move(part);
                    return true;
                };
            }
        }
        drive.d.plan = ver.plan_sink();

        std::unique_ptr<hero::core::ForesightSwap> fs_swap;
        {
            int main_dev = 0;
            cudaGetDevice(&main_dev);
            std::vector<int> devs{main_dev};
            for (auto& st : stages) devs.push_back(st->dev);
            std::vector<int> card((size_t) g.n_layers, 0);
            for (int64_t l = 0; l < g.n_layers; ++l) card[(size_t) l] = multi_gpu ? stage_of(l) : 0;
            fs_swap.reset(hero::core::foresight_swap_from_env(g.n_layers, g.n_expert, card, devs));
            drive.d.fs = fs_swap.get();
            if (fs_swap && drive.d.lookahead != nullptr) lookahead.set_foresight(fs_swap.get());
            src.set_foresight_swap(fs_swap.get());
        }

        struct FsDetach {
            hero::core::RouterLookahead* la;
            hero::core::FileExpertSource* src;
            ~FsDetach() { la->set_foresight(nullptr); src->set_foresight_swap(nullptr); }
        } fs_detach{&lookahead, &src};
        drive.d.pcie_num = fulcrum::share_units(o.pcie_frac);
        if (!attach_timeline()) return 1;
        const bool all_experts_resident = !host_res.empty() &&
            std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });

        {
            const char* tse = std::getenv("HERO_ROUTE_TAIL_SKIP");

            size_t cached_experts = 0;
            for (int32_t r : host_res) cached_experts += r >= 0 ? 1 : 0;

#if defined(HERO_USE_HIP)
            const double max_cached_default = n_stages > 1 ? 0.60 : 0.90;
#else
            const double max_cached_default = 0.90;
#endif
            const char* mcs = std::getenv("HERO_TAIL_SKIP_MAX_CACHED");
            const double max_cached = mcs != nullptr && mcs[0] != 0 ? std::atof(mcs) / 100.0 : max_cached_default;
            const bool nearly_all_cached = !host_res.empty() && !all_experts_resident &&
                                           (double) cached_experts >= max_cached * (double) host_res.size();

            bool nvfp4_experts = false;
            if (native_pack)
                for (const auto& f : hero::kernels::cpu::expert_layout().fmt)
                    nvfp4_experts = nvfp4_experts || f.gu_type == hero::kernels::cpu::kNvfp4Type ||
                                    f.d_type == hero::kernels::cpu::kNvfp4Type;
            const bool tail_default_path = !profile_text && tse == nullptr && !all_experts_resident && !nearly_all_cached && o.batch == 0 &&
                                           decode_defaults_arch_ok() &&
                                           o.peer_device < 0;
            const bool tail_default_ok = tail_default_path && !nvfp4_experts;
            if (tail_default_path && nvfp4_experts)
                std::fprintf(stderr, "hero serve: HERO_ROUTE_TAIL_SKIP is off by default with NVFP4 experts (it moved an NVFP4 "
                                     "pack's answers by about as much as its quantization does); HERO_ROUTE_TAIL_SKIP=7 turns it on\n");
            if (tse == nullptr && nearly_all_cached && o.batch == 0 && o.peer_device < 0 && decode_defaults_arch_ok())
                std::fprintf(stderr, "hero serve: HERO_ROUTE_TAIL_SKIP is off by default: %.1f%% of the experts are in the GPU cache, so "
                                     "few are missed and skipping them costs more draft acceptance than it saves; "
                                     "HERO_ROUTE_TAIL_SKIP=7 turns it on\n", 100.0 * (double) cached_experts / (double) host_res.size());
            if (tail_default_ok) hero::core::set_tail_skip_rank(7);
            if (hero::core::tail_skip_rank() > 0 && !all_experts_resident)
                std::fprintf(stderr, "hero serve: HERO_ROUTE_TAIL_SKIP=%d is ON%s: a missed expert that every token of a verify window routes at rank %d or "
                                     "lower is skipped (+10..20%% decode on 12-16 GB cards that miss experts, answers differ slightly from 0.1.41); "
                                     "HERO_ROUTE_TAIL_SKIP=0 turns it off\n", hero::core::tail_skip_rank(),
                             tse == nullptr ? " (default)" : "", hero::core::tail_skip_rank());
        }
        if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident)
            drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        fulcrum::ShareCalibration pcie_auto;
        if (o.pcie_frac_auto && !all_experts_resident && o.batch == 0 && o.peer_device < 0 && (n_stages == 1 || pcie_auto_split_ok())) {
            const auto& pl = hero::kernels::cpu::expert_layout();
            double sum = 0.0;
            for (int64_t l = 0; l < g.n_layers; ++l) sum += (double) pl.blob_bytes(l);
            pcie_auto.on = true;
            pcie_auto.link_gbps = o.pcie_probe_gbps;
            pcie_auto.blob_bytes = g.n_layers > 0 ? sum / (double) g.n_layers : 0.0;
        }

        auto pcie_auto_step = [&](double& req_pcie_frac) {
            if (!pcie_auto.on) return;
            double tc_us = 0.0, rate = 0.0;
            const double nf = req_pcie_frac == o.pcie_frac
                                  ? pcie_auto.window(drive.d.ms_run, drive.d.multi_misses, o.pcie_frac, &tc_us, &rate)
                                  : (pcie_auto.mark(drive.d.ms_run, drive.d.multi_misses), -1.0);
            if (nf < 0.0) return;
            std::fprintf(stderr, "hero serve: PCIe share: the CPU pool takes %.0f us per missed expert (%.1f GB/s of expert bytes), "
                                 "the link %.1f GB/s -> pcie_frac %.2f (was %.2f; --pcie-frac N fixes it, "
                                 "HERO_PCIE_FRAC_DEFAULT=old keeps the start-up rule)\n",
                         tc_us, rate, pcie_auto.link_gbps, nf, o.pcie_frac);
            o.pcie_frac = nf;
            req_pcie_frac = nf;
            drive.d.pcie_num = fulcrum::share_units(nf);
            split_drive.pcie_num[0] = drive.d.pcie_num;
            split_drive_b.pcie_num[0] = drive.d.pcie_num;
            for (int st = 1; st < n_stages; ++st) {
                GpuStage& gs = *stages[(size_t) st - 1];
                if (!(gs.link_gbps > 0.0)) continue;
                gs.pcie_frac = fulcrum::ShareCalibration::share(gs.link_gbps, rate);
                split_drive.pcie_num[st] = fulcrum::share_units(gs.pcie_frac);
                split_drive_b.pcie_num[st] = split_drive.pcie_num[st];
                std::fprintf(stderr, "hero serve: PCIe share: stage %d (link %.1f GB/s) -> pcie_frac %.2f\n", st + 1,
                             gs.link_gbps, gs.pcie_frac);
            }
        };

        std::vector<double> heat;
        if (!o.expert_profile_save.empty() && !all_experts_resident) {
            if (drive.d.usage.empty() || host_res.empty())
                std::fprintf(stderr, "hero serve: --expert-profile-save needs the adaptive tier (--adapt-every and "
                                     "--adapt-swaps above 0) and --expert-profile: nothing will be saved\n");
            else
                heat.assign(drive.d.usage.size(), 0.0);
        }
        Clock::time_point profile_saved_at = Clock::now();
        cudaStream_t adapt_stream = nullptr;
        if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
            std::fprintf(stderr, "hero serve: cannot create the refill stream\n");
            return 1;
        }

        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;
        std::vector<void*> pin_live;
        cudaEvent_t adapt_ev = nullptr;
        cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);

        hero::core::AdaptGate agate;
        bool aflipped = false;
        bool aov = false;
        int64_t aov_flips = 0;

        const bool aov_want = adapt_overlap();
        const char* aov_why = multi_gpu || !stages.empty() ? "not on a layer split"
                              : peer.valid() ? "not with --peer-device"
                              : remote_opt ? "not with --remote-expert-opt"
                              : o.adapt_async ? "not with --adapt-async"
                              : o.pipeline_windows > 0 ? "not with --pipeline-windows"
                              : pin_blobs_on() ? "not with page-locked swap sources"
                              : hero::core::dma_batch_mode() != 0 ? "not with HERO_DMA_BATCH"
                              : adapt_lag() != 1 || adapt_nowait() ? "not with HERO_ADAPT_LAG / HERO_ADAPT_NOWAIT"

                              : src.complement_ready() && !(std::getenv("HERO_ADAPT_OVERLAP_RESIDENT") &&
                                                            std::getenv("HERO_ADAPT_OVERLAP_RESIDENT")[0] == '1')
                                    ? "not in the resident RAM mode unless HERO_ADAPT_OVERLAP_RESIDENT=1"
                              : drive.d.usage.empty() ? "the adaptive tier is off"
                              : nullptr;
        if (aov_want) {
            if (aov_why == nullptr) {
                agate.ticks.resize((size_t) g.n_layers + 1);
                for (int64_t l = 0; l <= g.n_layers; ++l) agate.ticks[(size_t) l] = {&agate, (int32_t) l};
                agate.has.assign((size_t) g.n_layers, 0);
                if (!ver.set_adapt_gate(&agate)) aov_why = "the device-planned layers (HERO_VERIFY_DEVICE_PLAN) are on";

                const char* asig = std::getenv("HERO_ADAPT_SIGNAL");
#if defined(_WIN32)
                const bool sig_copy = asig != nullptr && asig[0] == 'c';
#else
                const bool sig_copy = !(asig != nullptr && asig[0] == 'h');
#endif
                if (aov_why == nullptr && !sig_copy)
                    std::fprintf(stderr, "hero serve: adaptive overlap signal: host functions%s\n",
                                 asig == nullptr ? " (the Windows default, #2188; HERO_ADAPT_SIGNAL=copy: a stream-ordered copy)" : "");
                if (aov_why == nullptr && sig_copy) {

                    int32_t* vals = nullptr; void* hp = nullptr;
                    std::vector<int32_t> iota((size_t) g.n_layers + 1);
                    for (size_t i = 0; i < iota.size(); ++i) iota[i] = (int32_t) i;
                    if (cudaMalloc((void**) &vals, iota.size() * 4) == cudaSuccess &&
                        cudaMemcpy(vals, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaHostAlloc(&hp, 64, cudaHostAllocPortable) == cudaSuccess) {
                        *(volatile int32_t*) hp = -1;
                        agate.hland = (volatile int32_t*) hp;
                        agate.dvals = vals;
                        std::fprintf(stderr, "hero serve: adaptive overlap signal: stream-ordered copies (HERO_ADAPT_SIGNAL=host: a host function)\n");
                    } else { (void) cudaGetLastError(); }
                }
            }
            aov = aov_why == nullptr;
            if (aov)
                std::fprintf(stderr, "hero serve: adaptive overlap (HERO_ADAPT_OVERLAP=0 turns it off): the adaptive tier's copies land while the next window runs "
                                     "(same tokens, a layer waits for its own copies)\n");
            else if (std::getenv("HERO_ADAPT_OVERLAP") != nullptr)
                std::fprintf(stderr, "hero serve: HERO_ADAPT_OVERLAP=1 is off: %s\n", aov_why);
        } else
            std::fprintf(stderr, "hero serve: adaptive overlap: off%s%s\n",
                         aov_why ? ": " : " (HERO_ADAPT_OVERLAP=1 turns it on)", aov_why ? aov_why : "");

        auto res_upload = [&]() -> cudaError_t {
            cudaError_t r = d_res != nullptr ? res_put(d_res) : cudaSuccess;
            for (auto& st : stages) {
                const hero::core::OnDevice on(st->dev);
                const cudaError_t e = res_put(st->d_res);
                if (r == cudaSuccess) r = e;
            }
            return r;
        };
        auto apply_pending = [&](bool wait) {
            if (peer.valid()) peer.apply_pending(wait);
            if (pending.empty()) return;
            if (wait) cudaEventSynchronize(adapt_ev);
            else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
            for (auto& st : stages)
                if (st->adapt_live) {
                    if (wait) cudaEventSynchronize(st->adapt_ev);
                    else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
                }
            for (auto& st : stages) st->adapt_live = false;
            unpin_blobs(pin_live);
            src.commit_exchanges();
            for (const auto& [i, slot] : pending) {
                host_res[(size_t) i] = slot;
                srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            }
            if (drive.d.evict_sync) {
                for (const auto& pr : pending) drive.d.res_dirty_idx.push_back(pr.first);
                drive.d.res_dirty = true;
            }
            pending.clear();
            pending_age = 0;
            agate.active.store(false, std::memory_order_release);
            aflipped = false;
            if (res_upload() == cudaSuccess) {
                drive.d.res_dirty = false;
                drive.d.res_dirty_idx.clear();
            }
        };

        const bool piped_groups = o.batch > 0 && o.batch_groups > 1 && !stages.empty();
        const bool serial_windows = !pipe && !piped_groups;
        const bool tier_lags = !drive.d.usage.empty() && (adapt_nowait() || adapt_lag() > 1);
        drive.d.evict_sync = serial_windows && tier_lags && adapt_evict_sync();
        if (piped_groups && tier_lags && adapt_evict_sync()) {
            ver.set_always_publish(true);
            for (auto& st : stages) st->ver.set_always_publish(true);
        }
        const bool res_checking = std::getenv("HERO_ADAPT_CHECKRES") != nullptr && serial_windows;
        std::vector<int32_t> res_back;
        int64_t res_windows = 0, res_bad = 0, res_bad_windows = 0;
        if (res_checking) {
            res_back.assign(host_res.size(), 0);
            drive.d.dres_check = res_back.data();
        }

        constexpr size_t kResPatchCap = 16384;
        std::vector<int> res_devs{-1};
        for (auto& st : stages) res_devs.push_back(st->dev);
        int32_t* res_pairs = drive.d.evict_sync ? res_pairs_alloc(kResPatchCap, res_devs) : nullptr;
        auto res_sync = [&](bool check, std::string& e) -> bool {
            if (drive.d.res_dirty) {
                const int64_t n = res_patch_pairs(drive.d.res_dirty_idx, host_res, res_pairs, kResPatchCap);
                cudaError_t r = cudaSuccess;
                if (n >= 0) {
                    if (d_res != nullptr) {
                        hero::kernels::res_patch(d_res, res_pairs, (int) n, ver.stream());
                        r = cudaGetLastError();
                    }
                    for (size_t k = 0; k < stages.size() && r == cudaSuccess; ++k) {
                        const hero::core::OnDevice on(stages[k]->dev);
                        hero::kernels::res_patch(stages[k]->d_res, res_pairs, (int) n, stages[k]->ver.stream());
                        r = cudaGetLastError();
                    }
                } else {
                    r = res_upload();
                }
                if (r != cudaSuccess) {
                    e = std::string("the residency table update failed: ") + cudaGetErrorString(r);
                    return false;
                }
                drive.d.res_dirty = false;
                drive.d.res_dirty_idx.clear();
            }
            if (!check) return true;
            cudaStreamSynchronize(ver.stream());
            for (auto& st : stages) {
                const hero::core::OnDevice on(st->dev);
                cudaStreamSynchronize(st->ver.stream());
            }
            int64_t bad = 0;
            for (auto& st : stages) {
                const hero::core::OnDevice on(st->dev);
                bad += res_check(st->d_res, host_res, res_back, g.n_expert, res_windows);
            }
            bad += res_check(d_res, host_res, res_back, g.n_expert, res_windows);
            ++res_windows;
            res_bad += bad;
            res_bad_windows += bad > 0;
            if ((res_windows & 255) == 0 || (bad > 0 && res_bad_windows <= 4))
                std::fprintf(stderr, "hero serve: res check: %lld windows, %lld with mismatches (%lld entries), "
                                     "%lld layer-windows with CPU experts and no activation published\n",
                             (long long) res_windows, (long long) res_bad_windows, (long long) res_bad,
                             (long long) drive.d.stale_x);
            return true;
        };
        struct PreLaunchOff {
            hero::core::Verifier& v;
            std::vector<std::unique_ptr<GpuStage>>& stages;
            hero::core::ExpertDispatch& d;
            int32_t* pairs;
            ~PreLaunchOff() {
                v.set_pre_launch(nullptr);
                for (auto& st : stages) st->ver.set_pre_launch(nullptr);
                d.dres_check = nullptr;
                if (pairs != nullptr) cudaFreeHost(pairs);
            }
        } pre_launch_off{ver, stages, drive.d, res_pairs};
        if (drive.d.evict_sync || res_checking) {
            ver.set_pre_launch([&](cudaStream_t, std::string& e) { return res_sync(res_checking, e); });
            for (auto& st : stages) st->ver.set_pre_launch([&](cudaStream_t, std::string& e) { return res_sync(false, e); });
            if (drive.d.evict_sync)
                std::fprintf(stderr, "hero serve: the adaptive tier's evictions reach the device's table before the next "
                                     "window (HERO_ADAPT_EVICT_SYNC=0: when its copies land)\n");
        }

        std::function<void()> adapt_fence;
        int64_t adapt_nswaps = 0;

        auto adapt = [&]() -> bool {
            if (!pending.empty()) return true;
            if (remote_opt && !remote_opt->adapt(drive.d.usage, host_res, pending, o.adapt_swaps, *srcp)) return false;
            struct Swap { float gain; int32_t layer, in, out; };
            std::vector<Swap> swaps;
            std::vector<std::pair<float, int32_t>> cand, vict;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                cand.clear();
                vict.clear();
                const float* u = drive.d.usage.data() + l * g.n_expert;
                const int32_t* r = host_res.data() + l * g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    if (r[e] < 0) { if (u[e] >= 2.0f && !(peer.valid() && peer.has(l, e)) && !(remote_opt && remote_opt->owns(l, e)) && !helper_holds(l, e)) cand.emplace_back(u[e], e); }
                    else vict.emplace_back(u[e], e);
                }
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + o.adapt_min_gain) break;
                    swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }
            }
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            if (aov) {
                std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.layer < b.layer; });
                agate.landed.store(-1, std::memory_order_release);
                if (agate.hland != nullptr) *agate.hland = -1;
                agate.has.assign((size_t) g.n_layers, 0);
                for (const Swap& s : swaps) agate.has[(size_t) s.layer] = 1;
            }

            auto home_of = [&](int64_t layer) -> SwapHome {
                const int stn = multi_gpu ? stage_of(layer) : 0;
                if (stn > 0) {
                    GpuStage* gs = stages[(size_t) stn - 1].get();
                    return {&gs->cache, gs->adapt_stream, gs->dev};
                }
                return {&xcache, adapt_stream, -1};
            };
            if (!resident_stage_swaps(src, host_res, g.n_expert, swaps, home_of)) return false;
            adapt_nswaps += (int64_t) swaps.size();
            if (pin_blobs_on()) {
                std::vector<std::pair<uintptr_t, uintptr_t>> spans;
                for (const Swap& s : swaps)
                    if (const uint8_t* b = srcp->blob_stable(s.layer, s.in))
                        spans.emplace_back((uintptr_t) b,
                                           (uintptr_t) b + hero::kernels::cpu::expert_layout().blob_bytes(s.layer));
                pin_blobs(std::move(spans), pin_live);
            }

            std::vector<int32_t> fenced_slots;
            if (adapt_fence && !swaps.empty()) {
                for (const Swap& s : swaps) {
                    const size_t out = (size_t) s.layer * g.n_expert + s.out;
                    fenced_slots.push_back(host_res[out]);
                    host_res[out] = hero::core::kNotResident;
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                adapt_fence();
            }
            bool main_live = false;

            const int dma_mode = multi_gpu ? 0 : hero::core::dma_batch_mode();
            std::vector<void*> cp_dst;
            std::vector<const void*> cp_src;
            std::vector<size_t> cp_bytes;
            for (size_t si = 0; si < swaps.size(); ++si) {
                const Swap& s = swaps[si];
                if (aov && (si == 0 || swaps[si - 1].layer != s.layer)) {

                    static const int slow_us = [] { const char* e = std::getenv("HERO_ADAPT_OVERLAP_SLOW_US"); return e ? std::atoi(e) : 0; }();
                    static int slow_arg = slow_us;
                    if (slow_us > 0)
                        cudaLaunchHostFunc(adapt_stream, [](void* p) { std::this_thread::sleep_for(std::chrono::microseconds(*(int*) p)); }, &slow_arg);
                }
                const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                const int32_t slot = fenced_slots.empty() ? host_res[out] : fenced_slots[si];
                const uint8_t* b = srcp->blob_stable(s.layer, s.in);
                nib::guard_raw(s.layer, "the adaptive tier's copy in");
                const int stn = multi_gpu ? stage_of(s.layer) : 0;
                GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
                const hero::core::OnDevice on(gs ? gs->dev : -1);
                if (dma_mode != 0 && slot >= 0 && b != nullptr) {
                    cp_dst.push_back(xcache.device_slot(slot));
                    cp_src.push_back(b);
                    cp_bytes.push_back((size_t) hero::kernels::cpu::expert_layout().blob_bytes(s.layer));
                    main_live = true;
                    host_res[out] = hero::core::kNotResident;
                    srcp->prefetch(s.layer, s.out);
                    pending.emplace_back((int32_t) in, slot);
                    continue;
                }
                if (slot < 0 || b == nullptr ||
                    adapt_copy_h2d(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b,
                                   (size_t) hero::kernels::cpu::expert_layout().blob_bytes(s.layer),
                                   gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: adaptive swap copy failed (layer %d, slot %d, pinned %d): %s\n",
                                 (int) s.layer, (int) slot, pin_live.empty() ? 0 : 1, cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
                if (gs) gs->adapt_live = true;
                else main_live = true;
                host_res[out] = hero::core::kNotResident;
                srcp->prefetch(s.layer, s.out);
                pending.emplace_back((int32_t) in, slot);
                if (aov && (si + 1 == swaps.size() || swaps[si + 1].layer != s.layer) &&
                    (agate.hland != nullptr
                         ? cudaMemcpyAsync((void*) agate.hland, agate.dvals + s.layer, 4, cudaMemcpyDeviceToHost, adapt_stream)
                         : cudaLaunchHostFunc(adapt_stream, [](void* p) {
                        auto* t = (hero::core::AdaptGate::Tick*) p;
                        int32_t cur = t->gate->landed.load(std::memory_order_relaxed);
                        while (cur < t->layer && !t->gate->landed.compare_exchange_weak(cur, t->layer, std::memory_order_release)) {}
                    }, &agate.ticks[(size_t) s.layer])) != cudaSuccess) {
                    (void) cudaGetLastError();
                    cudaStreamSynchronize(adapt_stream);
                    agate.landed.store((int32_t) g.n_layers, std::memory_order_release);
                }
            }
            if (drive.d.evict_sync && !swaps.empty()) {
                for (const Swap& s : swaps) drive.d.res_dirty_idx.push_back((int32_t) (s.layer * g.n_expert + s.out));
                drive.d.res_dirty = true;
            }
            if (!cp_dst.empty() && hero::core::copy_blobs(cp_dst.data(), cp_src.data(), cp_bytes.data(), cp_dst.size(),
                                                            adapt_stream, dma_mode) != cudaSuccess) {
                std::fprintf(stderr, "hero serve: adaptive swap copy failed (batched): %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);

            if (aov && agate.hland != nullptr && !swaps.empty()) (void) cudaStreamQuery(adapt_stream);
            (void) main_live;
            for (auto& st : stages)
                if (st->adapt_live) {
                    const hero::core::OnDevice on(st->dev);
                    cudaEventRecord(st->adapt_ev, st->adapt_stream);
                }

            for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
            if (peer.valid()) {
                std::vector<int32_t> r0 = host_res;
                for (const auto& [i, slot] : pending) r0[(size_t) i] = slot;
                std::string perr;
                if (!peer.adapt(drive.d.usage.data(), r0.data(),
                                o.peer_adapt_swaps >= 0 ? o.peer_adapt_swaps : o.adapt_swaps, perr)) {
                    std::fprintf(stderr, "hero serve: %s\n", perr.c_str());
                    return false;
                }
            }
            for (float& v : drive.d.usage) v *= o.adapt_decay;
            return true;
        };

        struct ASwap { int32_t layer, in, out, slot; int home; int64_t j; bool exchange; const uint8_t* from; };
        struct AHome { hero::core::ExpertCache* cache; cudaStream_t stream; cudaEvent_t ev; int dev; bool used; };
        enum class AState { Idle, Pick, CopyBack, SwapIn, RamFence, Commit };
        AState astate = AState::Idle;
        std::vector<ASwap> aswaps;
        std::vector<float> a_usage;
        std::vector<int32_t> a_res;
        int64_t a_win = 0, a_last = 0, a_rounds = 0, a_swapped = 0;
        double a_ms = 0;
        Clock::time_point a_t0;
        std::atomic<bool> a_err{false};
        double a_pick_ms = 0;
        size_t a_lo = 0, a_hi = 0, a_bi = 0;
        std::vector<AHome> ahomes;
        std::unique_ptr<JobThread> ajob;

        const bool a_arena = srcp == &arena_src;

        const int64_t a_cap = a_arena ? o.adapt_swaps : std::min<int64_t>(o.adapt_swaps, 96);
        const auto a_env = [](const char* name, int def) {
            const char* v = std::getenv(name);
            return v != nullptr && *v != 0 ? std::atoi(v) : def;
        };

        const bool a_inline = a_arena && a_env("HERO_ADAPT_PICK_INLINE", 1) != 0;
        const bool a_wait = a_arena && a_env("HERO_ADAPT_ASYNC_WAIT", 1) != 0;
        const size_t a_batch = a_arena ? (size_t) std::max(0, a_env("HERO_ADAPT_ASYNC_BATCH", 0)) : 0;

        const bool a_self = o.adapt_async_self && !o.adapt_async && a_arena && !drive.d.usage.empty();
        if ((o.adapt_async || a_self) && !drive.d.usage.empty() &&
            ((src.complement_ready() && src.exchange_capacity() >= 2 * a_cap) || a_arena)) {
            ahomes.push_back({&xcache, adapt_stream, adapt_ev, 0, false});
            for (auto& st : stages) ahomes.push_back({&st->cache, st->adapt_stream, st->adapt_ev, st->dev, false});
            if (o.adapt_async) {
                ajob = std::make_unique<JobThread>();
                std::fprintf(stderr, "hero serve: adaptive tier asynchronous (--adapt-async 1): up to %lld swaps per round, "
                                     "a round every %d windows%s\n", (long long) a_cap, o.adapt_every,
                             a_arena ? " (arena: copy-in only)" : "");
            } else {
                std::fprintf(stderr, "hero serve: adaptive tier: blocking, and the asynchronous tier is tried once the session "
                                     "shows the swaps hold the windows up (--adapt-async 0 or HERO_ADAPT_ASYNC=0: never)\n");
            }
        }
        hero::core::AdaptAsyncSelf asw;
        if (a_self && !ahomes.empty()) asw.arm();

        std::function<bool(int)> a_pl_idle;
        std::vector<uint8_t> a_back_due(ahomes.size(), 0), a_in_due(ahomes.size(), 0), a_ram_due(ahomes.size(), 0);
        std::vector<uint64_t> a_gap_seq(ahomes.size(), 0), a_ram_mark(ahomes.size(), 0);
        bool a_res_dirty = false;
        auto a_due = [](const std::vector<uint8_t>& v) {
            return std::any_of(v.begin(), v.end(), [](uint8_t b) { return b != 0; });
        };
        auto a_mark = [&](AHome& h) {
            const hero::core::OnDevice on(h.dev);
            if (cudaEventRecord(h.ev, h.stream) != cudaSuccess) a_err = true;
            (void) cudaStreamQuery(h.stream);
            h.used = true;
        };
        auto a_pick = [&]() {
            struct C { float gain; int32_t layer, in, out; };
            std::vector<C> all;
            std::vector<std::pair<float, int32_t>> cand, vict;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                cand.clear();
                vict.clear();
                const float* u = a_usage.data() + l * g.n_expert;
                const int32_t* r = a_res.data() + l * g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    if (r[e] < 0) { if (u[e] >= 2.0f && !helper_holds(l, e)) cand.emplace_back(u[e], e); }
                    else vict.emplace_back(u[e], e);
                }
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + o.adapt_min_gain) break;
                    all.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }
            }
            std::sort(all.begin(), all.end(), [](const C& a, const C& b) { return a.gain > b.gain; });
            aswaps.clear();
            for (const C& c : all) {
                if ((int64_t) aswaps.size() >= a_cap) break;
                const int32_t slot = a_res[(size_t) c.layer * g.n_expert + c.out];
                if (slot < 0) continue;

                const bool x = !a_arena && src.has_resident(c.layer, c.in) && !src.has_resident(c.layer, c.out);
                aswaps.push_back({c.layer, c.in, c.out, slot, multi_gpu ? stage_of(c.layer) : 0, (int64_t) aswaps.size(), x,
                                  nullptr});
            }
        };
        auto a_back = [&](int hi) {
            AHome& h = ahomes[(size_t) hi];
            bool any = false;
            {
                const hero::core::OnDevice on(h.dev);
                for (const ASwap& w : aswaps) {
                    if (w.home != hi || !w.exchange) continue;
                    nib::guard_raw(w.layer, "the async adaptive tier's copy back (a_back)");
                    if (const cudaError_t e = cudaMemcpyAsync(src.exchange_buffer(w.j, w.layer), h.cache->device_slot(w.slot),
                                                              (size_t) hero::kernels::cpu::expert_layout().blob_bytes(w.layer),
                                                              cudaMemcpyDeviceToHost, h.stream); e != cudaSuccess) {
                        std::fprintf(stderr, "hero serve: adaptive tier: copy back of layer %d slot %d (CUDA%d) failed: %s\n",
                                     (int) w.layer, (int) w.slot, h.dev, cudaGetErrorString(e));
                        a_err = true;
                    }
                    any = true;
                }
            }
            if (any) a_mark(h);
        };
        auto a_from = [&](const ASwap& w) -> const uint8_t* {
            if (a_arena) {
                const uint8_t* b = arena_src.blob_at(w.layer, w.in);
                if (b == nullptr) {
                    std::fprintf(stderr, "hero serve: adaptive tier: layer %d expert %d is not in the arena\n",
                                 (int) w.layer, (int) w.in);
                    a_err = true;
                }
                return b;
            }
            if (src.pinned(w.layer, w.in))
                if (const uint8_t* b = src.resident_blob(w.layer, w.in)) return b;

            uint8_t* bb = src.exchange_buffer(a_cap + w.j);
            if (bb == nullptr || !src.copy_blob(w.layer, w.in, bb)) {
                std::fprintf(stderr, "hero serve: adaptive tier: layer %d expert %d could not be read\n", (int) w.layer,
                             (int) w.in);
                a_err = true;
                return nullptr;
            }
            return bb;
        };
        auto a_in_one = [&](const ASwap& w, const uint8_t* b) {
            AHome& h = ahomes[(size_t) w.home];
            const hero::core::OnDevice on(h.dev);
            nib::guard_raw(w.layer, "the async adaptive tier's copy in (a_in_one)");
            if (const cudaError_t e = cudaMemcpyAsync(h.cache->device_slot(w.slot), b,
                                                      (size_t) hero::kernels::cpu::expert_layout().blob_bytes(w.layer),
                                                      cudaMemcpyHostToDevice, h.stream); e != cudaSuccess) {
                std::fprintf(stderr, "hero serve: adaptive tier: copy of layer %d into slot %d (CUDA%d) failed: %s\n",
                             (int) w.layer, (int) w.slot, h.dev, cudaGetErrorString(e));
                a_err = true;
            }
        };
        auto a_choose = [&]() {
            a_pick();
            for (AHome& h : ahomes) h.used = false;
            for (size_t hi = 0; hi < ahomes.size(); ++hi) a_back((int) hi);
        };
        auto a_copy_in = [&]() {
            std::vector<uint8_t> used(ahomes.size(), 0);
            for (size_t i = a_lo; i < a_hi; ++i) {
                const ASwap& w = aswaps[i];
                if (const uint8_t* b = a_from(w)) {
                    a_in_one(w, b);
                    used[(size_t) w.home] = 1;
                }
            }
            for (size_t hi = 0; hi < ahomes.size(); ++hi)
                if (used[hi]) a_mark(ahomes[hi]);
        };
        auto a_post_batch = [&]() {
            a_lo = a_bi;
            a_hi = a_batch > 0 ? std::min(aswaps.size(), a_bi + a_batch) : aswaps.size();
            a_bi = a_hi;
            ajob->post(a_copy_in);
        };
        auto a_stage_in = [&]() {
            for (ASwap& w : aswaps) w.from = a_from(w);
        };
        auto a_in = [&](int hi) {
            bool any = false;
            for (const ASwap& w : aswaps)
                if (w.home == hi && w.from != nullptr) {
                    a_in_one(w, w.from);
                    any = true;
                }
            if (any) a_mark(ahomes[(size_t) hi]);
        };
        auto a_ready = [&](bool wait) -> bool {
            if (wait) ajob->wait();
            else if (!ajob->idle()) return false;
            for (AHome& h : ahomes)
                if (h.used) {
                    const hero::core::OnDevice on(h.dev);
                    if (wait) { if (cudaEventSynchronize(h.ev) != cudaSuccess) a_err = true; }
                    else if (const cudaError_t q = cudaEventQuery(h.ev); q == cudaErrorNotReady) return false;
                    else if (q != cudaSuccess) a_err = true;
                }
            return true;
        };

        auto a_gap = [&](int st) {
            if (!a_pl_idle || st < 0 || st >= (int) ahomes.size() || !a_pl_idle(st)) return;
            ++a_gap_seq[(size_t) st];
            if (a_back_due[(size_t) st]) {
                a_back_due[(size_t) st] = 0;
                a_back(st);
            }
            if (a_in_due[(size_t) st] && ajob->idle()) {
                a_in_due[(size_t) st] = 0;
                a_in(st);
            }
        };
        auto a_picked = [&]() {
            for (AHome& h : ahomes) h.used = false;
            for (const ASwap& w : aswaps)
                if (w.exchange) a_back_due[(size_t) w.home] = 1;
            astate = AState::CopyBack;
            for (int st = 0; st < (int) ahomes.size(); ++st) a_gap(st);
        };

        auto adapt_tick = [&](bool drain, bool count = true) -> bool {
            if (!ajob) return true;
            if (!drain && count) ++a_win;
            const bool pl = (bool) a_pl_idle;
            if (pl)
                for (int st = 0; st < (int) ahomes.size(); ++st) a_gap(st);
            for (;;) {
                if (a_err.load()) return false;
                switch (astate) {
                case AState::Idle:
                    if (drain || a_win - a_last < (int64_t) o.adapt_every) return true;
                    a_last = a_win;
                    ++a_rounds;
                    a_t0 = Clock::now();
                    a_usage = drive.d.usage;
                    a_res = host_res;

                    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
                    for (float& v : drive.d.usage) v *= o.adapt_decay;
                    if (a_inline) {
                        const Clock::time_point tp0 = Clock::now();
                        a_pick();
                        a_pick_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                        for (AHome& h : ahomes) h.used = false;
                        astate = AState::CopyBack;
                        continue;
                    }
                    if (pl) {
                        ajob->post(a_pick);
                        astate = AState::Pick;
                    } else {
                        ajob->post(a_choose);
                        astate = AState::CopyBack;
                    }
                    return true;
                case AState::Pick:
                    if (!ajob->idle()) {
                        if (!drain) return true;
                        ajob->wait();
                    }
                    a_picked();
                    continue;
                case AState::CopyBack: {
                    if (a_due(a_back_due)) return true;
                    if (!a_ready(drain)) return true;
                    if (a_err.load()) return false;
                    size_t k = 0;
                    for (size_t i = 0; i < aswaps.size(); ++i) {
                        const ASwap w = aswaps[i];
                        const size_t out = (size_t) w.layer * g.n_expert + w.out;
                        if (host_res[out] != w.slot) continue;
                        if (w.exchange && !src.stage_exchange(w.layer, w.in, w.out, w.j)) {
                            std::fprintf(stderr, "hero serve: adaptive tier: stage_exchange refused layer %d in %d out %d\n",
                                         (int) w.layer, (int) w.in, (int) w.out);
                            return false;
                        }
                        host_res[out] = hero::core::kNotResident;
                        srcp->prefetch(w.layer, w.out);
                        aswaps[k++] = w;
                    }
                    aswaps.resize(k);
                    if (aswaps.empty()) {
                        a_ms += std::chrono::duration<double, std::milli>(Clock::now() - a_t0).count();
                        astate = AState::Idle;
                        continue;
                    }
                    for (AHome& h : ahomes) h.used = false;
                    if (pl) {
                        a_res_dirty = true;
                        for (const ASwap& w : aswaps) a_in_due[(size_t) w.home] = 1;
                        ajob->post(a_stage_in);
                    } else {
                        res_upload();
                        a_lo = a_hi = a_bi = 0;
                        a_post_batch();
                    }
                    astate = AState::SwapIn;
                    if (!drain) return true;
                    continue;
                }
                case AState::SwapIn:
                    if (a_due(a_in_due)) return true;
                    if (!a_ready(drain || a_wait)) return true;
                    if (a_err.load()) return false;
                    for (size_t i = pl ? 0 : a_lo; i < (pl ? aswaps.size() : a_hi); ++i) {
                        const ASwap& w = aswaps[i];
                        host_res[(size_t) w.layer * g.n_expert + w.in] = w.slot;
                        srcp->release(w.layer, w.in);
                    }
                    if (pl) a_res_dirty = true;
                    else res_upload();
                    a_swapped += pl ? (int64_t) aswaps.size() : (int64_t) (a_hi - a_lo);
                    if (!pl && a_bi < aswaps.size()) {
                        for (AHome& h : ahomes) h.used = false;
                        a_post_batch();
                        if (!drain) return true;
                        continue;
                    }
                    if (pl)
                        for (const ASwap& w : aswaps)
                            if (w.exchange) {
                                a_ram_due[(size_t) w.home] = 1;
                                a_ram_mark[(size_t) w.home] = a_gap_seq[(size_t) w.home];
                            }
                    astate = AState::RamFence;
                    continue;
                case AState::RamFence:
                    if (a_arena) {
                        astate = AState::Commit;
                        continue;
                    }
                    if (pl)
                        for (size_t hi = 0; hi < ahomes.size(); ++hi)
                            if (a_ram_due[hi] && a_gap_seq[hi] <= a_ram_mark[hi]) return true;
                    std::fill(a_ram_due.begin(), a_ram_due.end(), (uint8_t) 0);
                    astate = AState::Commit;
                    if (src.exchange_rotation()) continue;
                    ajob->post([&] { src.commit_copies(); });
                    if (!drain) return true;
                    continue;
                case AState::Commit:
                    if (!a_ready(drain)) return true;
                    if (a_err.load()) return false;
                    if (!a_arena) src.commit_flip();
                    a_ms += std::chrono::duration<double, std::milli>(Clock::now() - a_t0).count();
                    aswaps.clear();
                    astate = AState::Idle;
                    continue;
                }
            }
        };

        auto adapt_quiesce = [&] {
            cudaDeviceSynchronize();
            apply_pending(true);
            if (!adapt_tick(true)) {
                a_err = true;
                if (ajob) ajob->wait();
                cudaDeviceSynchronize();
            }
        };

        auto a_pl_settle = [&]() {
            if (!ajob || !a_pl_idle) return;
            ajob->wait();
            bool idle = true;
            for (int st = 0; st < (int) ahomes.size(); ++st) idle = idle && a_pl_idle(st);
            if (idle) {
                if (astate == AState::Pick) a_picked();
                for (int st = 0; st < (int) ahomes.size(); ++st) a_gap(st);
                if (a_res_dirty) res_upload();
            } else {
                std::fprintf(stderr, "hero serve: adaptive tier: a window is still in flight after the pipelined loop\n");
                a_err = true;
            }
            a_pl_idle = nullptr;
            a_res_dirty = false;
        };

        auto save_profile = [&](const char* why) {
            if (heat.empty()) return;
            std::vector<uint8_t> resident(host_res.size(), 0);
            for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
            for (const auto& p : pending) resident[(size_t) p.first] = 1;
            if (astate == AState::SwapIn)
                for (const ASwap& w : aswaps) resident[(size_t) w.layer * g.n_expert + w.in] = 1;
            std::string e;
            const auto ranked = hero::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                                   profile_loaded);
            if (hero::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
                std::fprintf(stderr, "hero serve: expert profile saved to %s (%s)\n", o.expert_profile_save.c_str(),
                             why);
            else
                std::fprintf(stderr, "hero serve: the expert profile was not saved: %s\n", e.c_str());
            profile_saved_at = Clock::now();
        };

        struct StdinShared {
            std::atomic<bool> stop_req{false};
            std::mutex mu;
            std::condition_variable cv;
            std::deque<std::string> lines;
            bool eof = false;
        };
        const auto in_shared = std::make_shared<StdinShared>();
        std::atomic<bool>& stop_req = in_shared->stop_req;
        std::mutex& in_mu = in_shared->mu;
        std::condition_variable& in_cv = in_shared->cv;
        std::deque<std::string>& in_lines = in_shared->lines;
        bool& in_eof = in_shared->eof;
        std::thread([st = in_shared] {
            hero::platform::name_this_thread("hero-stdin");
            hero::aux_cpus::pin_current_thread();

            std::string l, buf;
            char chunk[4096];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n');
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        return true;
                    }
#if defined(_WIN32)
                    const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        return true;
                    }
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { st->stop_req.store(true); continue; }
                std::lock_guard<std::mutex> lk(st->mu);
                st->lines.push_back(l);
                st->cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(st->mu);
            st->eof = true;
            st->cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& out) -> bool {
            std::unique_lock<std::mutex> lk(in_mu);
            in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
            if (in_lines.empty()) return false;
            out = std::move(in_lines.front());
            in_lines.pop_front();
            return true;
        };
        sp.should_stop = [&] { return stop_req.load(); };

        if (ram_adapt2.on && ram_adapt2.prompt_w > 0.0f) {
            ram_adapt2.seed.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
            sp.on_routes = [&](int64_t l, const int32_t* ids, int64_t n) {
                if (l < 0 || l >= g.n_layers || n <= 0) return;
                const float per = ram_adapt2.prompt_w * 20.0f * (float) g.n_expert_used / (float) n;
                float* sd = ram_adapt2.seed.data() + l * g.n_expert;
                for (int64_t i = 0; i < n; ++i)
                    if (ids[i] >= 0 && ids[i] < g.n_expert) sd[ids[i]] += per;
            };
        }

        const bool trace = std::getenv("HERO_TRACE") != nullptr;
        auto tr = [&](const char* what, long long a = -1, long long b = -1) {
            if (!trace) return;
            static Clock::time_point t0;
            static bool t0_set = false;
            if (!t0_set) { t0 = Clock::now(); t0_set = true; }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "hero trace: %s %lld %lld %.1f ms\n", what, a, b, ms);
            std::fflush(stderr);
        };
        {

            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);

            free_b = std::min(free_b, hero::core::device_free_bytes());

            const int64_t free_mib = (int64_t) (free_b >> 20);
            if (free_mib >= 256) {
                std::fprintf(stderr, "hero serve: %lld MiB of VRAM free with everything loaded\n", (long long) free_mib);
#ifdef _WIN32
                if (free_mib < 512 && o.prefill_auto)
                    std::fprintf(stderr, "hero serve: that is little room for the verify windows' buffers under WDDM; if the "
                                         "engine exits right after this line, --prefill auto:8192 (a smaller prompt chunk "
                                         "borrows fewer cache slots) or a larger --vram-reserve-mib leaves more\n");
#endif
                rss_probe("serving");
            } else if (reserve_adapted) {

                std::fprintf(stderr, "hero serve: WARNING: %lld MiB of VRAM free with everything loaded - this card "
                                     "only just fits the model (the VRAM reserve was lowered to %d MiB so the expert "
                                     "cache fits): requests may stall. Close other programs that use the GPU, or lower "
                                     "--max-context\n", (long long) free_mib, o.vram_reserve_mib);
            } else {
                std::fprintf(stderr, "hero serve: %lld MiB of VRAM free with everything loaded - LOW: requests may stall;"
                                     " add --vram-reserve-mib %lld to the config's args (or lower --max-context)\n",
                             (long long) free_mib, (long long) (o.vram_reserve_mib + 512 - free_mib));

                if (!auto_cache)
                    std::fprintf(stderr, "hero serve: the expert cache was set with --expert-cache (%lld slots): a "
                                         "smaller one - or --expert-cache auto, which checks the free VRAM once the "
                                         "slots are written - leaves room; decode can be several times slower with the "
                                         "card this full\n", (long long) xcache.slots());
            }

            for (const auto& stp : stages) {
                const hero::core::OnDevice on(stp->dev);
                size_t sf = 0, stot = 0;
                if (cudaMemGetInfo(&sf, &stot) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                const int64_t sf_mib = (int64_t) (sf >> 20);
                const int later_reserve = o.vram_reserve_later_mib >= 0 ? o.vram_reserve_later_mib : o.vram_reserve_mib;
                if (sf_mib >= 512)
                    std::fprintf(stderr, "hero serve: CUDA%d: %lld MiB of VRAM free with everything loaded\n", stp->dev,
                                 (long long) sf_mib);
                else
                    std::fprintf(stderr, "hero serve: CUDA%d: %lld MiB of VRAM free with everything loaded - LOW: its window "
                                         "graphs are captured on first use and need room too, and %s; add "
                                         "--vram-reserve-later-mib %lld to the config's args (or lower --max-context)\n",
                                 stp->dev, (long long) sf_mib,
#ifdef _WIN32
                                 "under WDDM a full card pages instead of failing, which can stall a request for good (#2192)",
#else
                                 "a full card can stall a request",
#endif
                                 (long long) (later_reserve + 768 - sf_mib));
                if (sf_mib < 512) {
                    hero::program::stage_reserve::Inputs rin;
                    rin.base_reserve_mib = later_reserve;
                    rin.prompt_buffers_mib = split_pf_mib;
                    rin.later = true;
                    rin.pipe_window_mib = kPipeWindowMib;
                    const std::string why = hero::program::gpu_report::planned_vs_free_text(
                        hero::program::stage_reserve::reserve_mib(rin), sf_mib);
                    if (!why.empty()) std::fprintf(stderr, "hero serve: CUDA%d: %s\n", stp->dev, why.c_str());
                }
            }
        }

        {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);

            const int64_t slots_primary = (int64_t) xcache.slots();
            const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
            int64_t slots_all = slots_primary, mib_all = mib_primary;
            for (const auto& st : stages) {
                slots_all += (int64_t) st->cache.slots();
                mib_all += (int64_t) (st->cache.bytes() >> 20);
            }
            for (int r = 0; r < 3; ++r)
                if (o.expert_cache_remote[(size_t) r] > 0) {
                    slots_all += remote_experts[(size_t) r].resident();
                    mib_all += (int64_t) (remote_experts[(size_t) r].gib() * 1024.0);
                }
            std::printf("INFO logit_bias=1 context=%lld kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                        "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                        "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                        "spec_min_p=%.2f conversation_cache_mib=%lld conversation_cache_slots=%d "
                        "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%lld "
                        "tail_role_token=%lld vram_elastic=%d "
                        "prefill_cap=%lld prefill_stages=%d stream_all_min=%lld prefill_pipe=%g%s engine=" HERO_VERSION "\n",
                        (long long) o.max_context, o.kv.c_str(),
                        (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                         ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                        (long long) slots_all, (long long) mib_all,
                        (long long) slots_primary, (long long) mib_primary,
                        o.spec, o.mtp_max_t,
                        o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                        (long long) ((o.mmap_experts ? src.resident_bytes() : hero::kernels::cpu::expert_layout().total) >> 20),
                        pool.workers(), o.pcie_frac,
                        o.spec_min_p, (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                        (long long) o.conversation_cache_min_free_mib, (long long) o.conversation_cache_min_tokens,
                        (long long) o.tail_role_token, xcache.segmented() ? 1 : 0,

                        (long long) o.prefill_chunk, sp.stage_count(),
                        (long long) hero::prefill::Prefill::stream_all_min_tokens(),
                        hero::prefill::Prefill::pipe_setting(),
                        o.batch > 0 ? (" batch_slots=" + std::to_string(o.batch) +
                                       " slot_cache=" + std::to_string(o.prompt_cache > 0 ? 1 : 0) +
                                       " batch_groups=" + std::to_string(o.batch_groups)).c_str() : "");
        }

        {
            const char* ws = std::getenv("HERO_WATCHDOG_S");
            const int limit = ws ? std::atoi(ws) : 60;

            const char* wio = std::getenv("HERO_WATCHDOG_IO_S");
            const int io_limit = wio ? std::atoi(wio) : limit * 10;
            if (limit > 0)
                std::thread([limit, io_limit] {
                    hero::platform::name_this_thread("hero-watchdog");
                    hero::aux_cpus::pin_current_thread();
                    hero::core::Progress& p = hero::core::progress();
                    uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                    auto since = std::chrono::steady_clock::now();
                    auto io_since = since;
                    uint64_t io_last = file_tier_activity();
                    auto io_active_at = since;
                    bool io_noted = false;
                    for (;;) {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        const auto now = std::chrono::steady_clock::now();
                        const uint64_t b = p.beats.load();
                        if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; io_since = now; io_active_at = now; io_noted = false; io_last = file_tier_activity(); continue; }
                        {
                            const uint64_t a = file_tier_activity();
                            if (a >= io_last + 16) io_active_at = now;
                            io_last = a;
                        }
                        if (now - since < std::chrono::seconds(limit)) continue;
                        if (io_limit > limit && now - io_since < std::chrono::seconds(io_limit)) {

                            if (now - io_active_at < std::chrono::seconds(10)) {
                                if (!io_noted) {
                                    io_noted = true;
                                    std::fprintf(stderr, "hero serve: no step finished for %d s, but the file tier is still being read "
                                                         "(slow storage or low RAM): waiting up to %d s in all (HERO_WATCHDOG_IO_S) (#1407)\n",
                                                 limit, io_limit);
                                }
                                continue;
                            }
                        }

                        if (hero::core::progress_now_ms() < p.allow_until_ms.load()) continue;
                        std::fprintf(stderr, "hero serve: no progress for %d s during a request (%s) - stopping "
                                             "the engine so the server starts it again (issue #29)%s\n",
                                     limit, stage_text().c_str(),
                                     launch_blocking() ? "; CUDA_LAUNCH_BLOCKING=1 is set, and no verify window can "
                                                         "finish with it (#1341)" : "");
                        stall_report(stderr, p.ticks.load() - ticks_at);
                        hero::core::release_gpu_waits(stderr);
                        std::fflush(stderr);
                        std::abort();
                    }
                }).detach();
        }
        hero::core::pin_sim_report("at READY");
        hero::core::pin_reserve_release_hard();
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        std::string line;
        int64_t rounds = 0;
        const int S = o.spec;
        const int S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, S) : S;
        if (use_mtp && S_mtp < S) mtp.set_max_drafts(S_mtp - 1);

        else if (use_mtp && mtp.max_t() > S_mtp) mtp.set_max_drafts(S_mtp - 1);
        hero::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        hero::spec::DraftPolicy policy(S);
        const bool spec_cost = [] { const char* v = std::getenv("HERO_SPEC_COST"); return v != nullptr && v[0] == '1'; }();
        hero::spec::DraftPolicy::ChainState chain_st;
        int chain_rows = 1;
        policy.set_robust(spec_cost);
        if (spec_cost && use_mtp)
            mtp.set_chain_rule([&](int idx, float pj) {
                const bool k = policy.keep_draft(chain_st, idx, pj, S_mtp);
                chain_rows = chain_st.best_rows;
                return k;
            });

        constexpr int64_t kImagePad = 248056;
        bool mrope_identity = true;
        std::vector<float> img_rows;
        std::vector<const float*> row_ptr;

        std::vector<std::pair<int32_t, int32_t>> vram_evicted;
        const int64_t chunk_full = o.prefill_chunk;
        auto relend = [&]() {
            if (pf_parts.empty() || pf_parts[0].first < 0) return;
            PfPart& p = pf_parts[0];
            const int64_t live = xcache.slots();
            auto fits = [&](int64_t c) {
                const int64_t k = part_slots(p, c);
                return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > kAutoLendPct * live);
            };
            int64_t c = chunk_full;
            while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
            o.prefill_chunk = c;
            p.first = (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
            p.first_now = -1;
        };
        auto vram_command = [&](const std::string& cmd, std::string& e) -> bool {

            char* end = nullptr;
            const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
            if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
            if (!xcache.segmented()) {
                e = "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
                return false;
            }
            if (src.complement_ready()) {
                e = "VRAM: not with the resident low-RAM mode (the cache holds experts RAM does not)";
                return false;
            }
            if (peer.valid()) { e = "VRAM: not with --peer-device"; return false; }
            for (const PfPart& p : pf_parts)
                if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
            if (!ver.wait_commit(e)) return false;
            adapt_quiesce();
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto t0 = Clock::now();
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
            const int64_t before = xcache.slots();

            const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
                128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
            std::string note;
            if ((int64_t) free_b < want_free) {
                const int64_t floor_b = xcache.bytes_of(floor_slots);
                int64_t keep = mapped - (want_free - (int64_t) free_b);
                if (keep < floor_b) {
                    keep = floor_b;
                    note = " (the cache keeps its smallest size: the prompt path's buffers)";
                }
                if (!xcache.shrink(keep, e)) return false;
                const int64_t live = xcache.slots();
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= live) {
                        vram_evicted.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = hero::core::kNotResident;
                    }
                res_upload();
            } else if (mapped < xcache.full_bytes()) {
                std::string gerr;
                if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
                const int64_t live = xcache.slots();
                std::string ferr;
                std::vector<std::pair<int32_t, int32_t>> keep_out;
                for (const auto& [i, slot] : vram_evicted) {
                    if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
                    const int64_t layer = i / g.n_expert;
                    int64_t pick = i;
                    if (host_res[(size_t) i] >= 0) {
                        pick = -1;
                        float best = -1.0f;
                        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                            const size_t j = (size_t) (layer * g.n_expert + ex);
                            if (host_res[j] >= 0) continue;
                            const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                            if (u > best) { best = u; pick = (int64_t) j; }
                        }
                    }
                    if (pick < 0) continue;
                    const uint8_t* b = srcp->blob_stable(layer, pick % g.n_expert);
                    if (b == nullptr || !xcache.fill_slot_queued(slot, b, ferr,
                            (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(layer))) {
                        e = "VRAM: refilling the cache failed: " + ferr;
                        return false;
                    }
                    srcp->note_async_read(b, nullptr);
                    host_res[(size_t) pick] = slot;
                }
                vram_evicted.swap(keep_out);
                if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; return false; }
                res_upload();
            }
            relend();
            cudaMemGetInfo(&free_b, &total_b);
            std::fprintf(stderr, "hero serve: VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                                 "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s\n",
                         reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                         (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                         (long long) (free_b >> 20), (long long) o.prefill_chunk,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
            std::printf("VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld expert_cache_mib=%lld "
                        "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld\n", reserve,
                        (long long) xcache.slots(), (long long) xcache.full_slots(),
                        (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                        (long long) (free_b >> 20), (long long) o.prefill_chunk);
            return true;
        };

        struct BSlot {
            bool active = false, stop = false;
            int32_t x = 0;
            std::array<int32_t, hero::kernels::kVerifyMaxT> draft{};
            bool draft_ready = false;
            int n_drafts = 1;
            int64_t p = 0;
            int64_t produced = 0, max_new = 0;
            Clock::time_point t0;

            std::vector<int32_t> ids;
            bool cached = false;
            bool cvec = true;
            bool img = false;

            std::vector<ConvCheckpoint> checks;

            bool partial = false, partial_from0 = false;

            bool tainted = false;
            ConvCheckpoint::PromptPlan partial_plan;
        };
        std::vector<BSlot> bs((size_t) std::max(o.batch, 0));

        double bt_run = 0, bt_commit = 0, bt_emit = 0;
        double bt_wait0 = 0, bt_pool0 = 0;
        int64_t bt_miss0 = 0, bt_hits0 = 0, bt_pcie0 = 0;
        int64_t bt_windows = 0, bt_rows = 0, bt_tokens = 0, bt_accepted = 0;
        int64_t pipe_rows = 0;

        std::vector<double> bt_stage_wait0, bt_stage_pool0;
        int64_t bt_cpu_ent0 = 0, bt_off_ent0 = 0;

        int64_t ba_window = 0, bt_adapt_rounds = 0, bt_adapt_swaps = 0;
        double bt_adapt_wait = 0;
        bool in_prompt_read = false;
        double serve_adapt_drain_ms = 0.0;
        int64_t bt_a_rounds0 = 0, bt_a_swapped0 = 0;
        Clock::time_point bt_start = Clock::now();
        const char* batch_telemetry_env = std::getenv("HERO_BATCH_TELEMETRY");
        const bool batch_telemetry_enabled = batch_telemetry_env != nullptr &&
                                             batch_telemetry_env[0] == '1' && batch_telemetry_env[1] == '\0';
        hero::core::BatchWindowSampler batch_telemetry(batch_telemetry_enabled);
        auto report_batch_window = [&](int processed_rows, int active_rows, bool idle, Clock::time_point started) {
            if (!batch_telemetry_enabled) return;
            const auto sample = batch_telemetry.complete(processed_rows, active_rows, idle, started, Clock::now());
            if (!sample) return;
            std::printf("BSTAT %lld %lld %lld %lld\n", (long long) sample->windows,
                        (long long) sample->processed_rows, (long long) sample->active_rows,
                        (long long) sample->elapsed_ms);
            std::fflush(stdout);
        };
        int admit_slot = -1;
        long long admit_max_new = 0;
        auto batch_on = [&] { for (const BSlot& b : bs) if (b.active) return true; return false; };
        auto try_next_line = [&](std::string& out) -> bool {
            std::lock_guard<std::mutex> lk(in_mu);
            if (in_lines.empty()) return false;
            out = std::move(in_lines.front());
            in_lines.pop_front();
            return true;
        };

        static const bool slot_copy_direct = [] {
            const char* v = std::getenv("HERO_SLOT_COPY_DIRECT");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        auto direct_slot_copy = [&](bool into_slot, int b, const std::vector<int32_t>& ids, std::string& e) -> bool {
            const int64_t upto = (int64_t) ids.size();
            auto sync_all = [&]() {
                bool ok = true;
                for (size_t k = 0; k < bslot_ss.size(); ++k) {
                    const hero::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                    ok = cudaDeviceSynchronize() == cudaSuccess && ok;
                }
                return ok;
            };

            auto failed = [&]() { (void) sync_all(); return false; };
            if (!sync_all()) { e = "batch slot copy: device sync failed"; return false; }

            const bool queued = slot_copy_batchsync_env();
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                hero::core::SessionState& main_ss = k == 0 ? ss : stages[k - 1]->ss;
                hero::core::SessionState& slot_ss = *bslot_ss[k][(size_t) b];
                hero::core::SessionState& from = into_slot ? main_ss : slot_ss;
                hero::core::SessionState& to = into_slot ? slot_ss : main_ss;
                const hero::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                if (!hero::core::conversation_checkpoint_copy(from, to, ids, g, e, queued)) return failed();
                for (int64_t j = 0; j < from.qsa_alloc; ++j)
                    if (!hero::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                            to.qsa_states[to.qsa_ord0 + j], g, upto, true, e, queued))
                        return failed();
            }
            if (!sync_all()) { e = "batch slot copy: device sync failed"; return false; }
            return true;
        };
        auto copy_to_slot = [&](int b, const std::vector<int32_t>& ids, std::string& e) -> bool {
            const int64_t upto = (int64_t) ids.size();
            if (slot_copy_direct) {
                if (!direct_slot_copy(true, b, ids, e)) return false;
            } else
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                hero::core::SessionState& from = k == 0 ? ss : stages[k - 1]->ss;
                hero::core::SessionState& to = *bslot_ss[k][(size_t) b];
                const hero::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
                hero::core::ConversationCheckpoint ck;
                ck.ids = ids;
                if (!hero::core::conversation_checkpoint_save(ck, from, g, e) ||
                    !hero::core::conversation_checkpoint_restore(ck, to, g, e))
                    return false;
                for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                    hero::core::ConversationKv img;
                    if (!hero::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                        return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
                    if (!hero::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                        return false;
                }
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
            }
            if (batch_mtp) {

                const hero::core::OnDevice on_mtp(mtp.device());
                hero::core::ConversationKv image;
                if (!mtp.idle(e) || !slot_mtp[(size_t) b]->idle(e) ||
                    !hero::core::conversation_kv_save(image, mtp.kv_state(), draft_geometry, upto, false, e) ||
                    !hero::core::conversation_kv_restore(image, slot_mtp[(size_t) b]->kv_state(),
                                                           draft_geometry, upto, false, e) ||
                    cudaDeviceSynchronize() != cudaSuccess)
                    return false;
                slot_mtp[(size_t) b]->set_prompt_len(upto);
            }
            return true;
        };

        auto copy_from_slot = [&](int b, const ConvCheckpoint* at, std::string& e) -> bool {

            conversations.take_reuse();
            const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
            if (at != nullptr && at->stage_parts.size() != stages.size()) { e = "a checkpoint without its stage parts"; return false; }
            if (slot_copy_direct && at == nullptr) {
                if (!direct_slot_copy(false, b, bs[(size_t) b].ids, e)) return false;
            } else
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                hero::core::SessionState& from = *bslot_ss[k][(size_t) b];
                hero::core::SessionState& to = k == 0 ? ss : stages[k - 1]->ss;
                const hero::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                if (at != nullptr) {
                    if (!hero::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, g, e))
                        return false;
                } else {
                    hero::core::ConversationCheckpoint ck;
                    ck.ids = bs[(size_t) b].ids;
                    if (!hero::core::conversation_checkpoint_save(ck, from, g, e) ||
                        !hero::core::conversation_checkpoint_restore(ck, to, g, e))
                        return false;
                }
                for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                    hero::core::ConversationKv img;
                    if (!hero::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                        return false;
                    if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
                    if (!hero::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                        return false;
                }
                if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
            }
            if (batch_mtp) {

                const hero::core::OnDevice on_mtp(mtp.device());
                hero::core::ConversationKv image;
                if (!slot_mtp[(size_t) b]->idle(e) || !mtp.idle(e) ||
                    !hero::core::conversation_kv_save(image, slot_mtp[(size_t) b]->kv_state(),
                                                        draft_geometry, upto, false, e) ||
                    !hero::core::conversation_kv_restore(image, mtp.kv_state(), draft_geometry, upto, false, e) ||
                    cudaDeviceSynchronize() != cudaSuccess)
                    return false;
                mtp.set_prompt_len(upto);
            }
            return true;
        };
        auto stage_verifier = [&](int k) -> hero::core::Verifier& { return k == 0 ? ver : stages[(size_t) k - 1]->ver; };

        auto park_slot = [&](int b) {
            BSlot& sl = bs[(size_t) b];
            if (!conversations.enabled() || sl.active || !sl.cached || sl.img || sl.ids.empty()) return;
            auto prefix_of = [&](const std::vector<int32_t>& whole) {
                return whole.size() >= sl.ids.size() && std::equal(sl.ids.begin(), sl.ids.end(), whole.begin());
            };
            const bool in_main = live_ok && cvec_cached == sl.cvec && prefix_of(live) &&
                                 imgs_below(live_imgs, (int64_t) sl.ids.size()).empty();
            if (in_main || conversations.holds(sl.ids, {}, sl.cvec)) return;
            if (use_mtp && !batch_mtp) {
                std::fprintf(stderr, "hero serve: conversation cache: slot %d not parked before its overwrite (its %zu tokens "
                                     "have no per-slot draft K/V without --batch-mtp)\n", b, sl.ids.size());
                return;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "hero serve: conversation cache: slot %d not parked before its overwrite (device sync "
                                     "failed)\n", b);
                return;
            }
            std::string why;
            if (batch_mtp && !slot_mtp[(size_t) b]->idle(why)) {
                std::fprintf(stderr, "hero serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                             b, why.c_str());
                return;
            }
            const size_t n_st = stages.size();
            static const std::vector<ImgKey> no_imgs;
            ParkSource src{sl.ids, no_imgs, sl.checks, sl.cvec, *bslot_ss[0][(size_t) b], {},
                           (n_st > 0 && !mtp_first) || !batch_mtp ? nullptr : &slot_mtp[(size_t) b]->kv_state(),
                           batch_mtp && !mtp_first && n_st > 0 ? &slot_mtp[(size_t) b]->kv_state() : nullptr, false,
                           " from slot " + std::to_string(b)};
            for (size_t k = 1; k < bslot_ss.size(); ++k) src.stage_sessions.push_back(bslot_ss[k][(size_t) b].get());
            try {
                if (park_source(src, 0)) return;

                std::fprintf(stderr, "hero serve: conversation cache: slot %d not parked before its overwrite (%s)\n",
                             b, err.empty() ? "the snapshot failed" : err.c_str());
                err.clear();
                (void) checkpoint_failure_is_survivable();
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "hero serve: conversation cache: allocation failed; skip parking slot %d\n", b);
            }
        };

        auto batch_step = [&]() -> bool {
            int S = 0;
            int rows[hero::kernels::kVerifyMaxT] = {};
            int32_t tok[hero::kernels::kVerifyMaxT] = {}, outb[hero::kernels::kVerifyMaxT] = {};
            int64_t pos[hero::kernels::kVerifyMaxT] = {};
            int first[hero::kernels::kVerifyMaxT] = {}, active[hero::kernels::kVerifyMaxT] = {};
            static size_t next_slot = 0;

            int A = 0;
            for (size_t offset = 0; offset < bs.size() && S + (batch_mtp ? 2 : 1) <= hero::kernels::kVerifyMaxT; ++offset) {
                const int b = (int) ((next_slot + offset) % bs.size());
                if (bs[(size_t) b].active) {
                    first[A] = S;
                    active[A++] = b;
                    rows[S] = b;
                    tok[S] = bs[(size_t) b].x;
                    pos[S] = bs[(size_t) b].p;
                    ++S;
                    if (batch_mtp) {
                        rows[S] = b;
                        if (!bs[(size_t) b].draft_ready) {
                            err = "batch MTP: a live slot has no draft";
                            return false;
                        }
                        tok[S] = bs[(size_t) b].draft[0];
                        pos[S] = bs[(size_t) b].p + 1;
                        ++S;
                    }
                }
            }
            if (batch_mtp && A > 0) next_slot = ((size_t) active[A - 1] + 1) % bs.size();
            if (S == 0) return true;
            const bool was_busy = hero::core::progress().busy.load();
            hero::core::progress().busy.store(true);
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            apply_pending(false);

            if (ajob && !in_prompt_read) {
                const Clock::time_point ta = Clock::now();
                if (!adapt_tick(false)) {
                    std::printf("ERR an adaptive refill failed\n");
                    return false;
                }
                bt_adapt_wait += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            }
            if (bt_windows == 0) {
                bt_start = Clock::now();
                bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
                bt_miss0 = drive.d.multi_misses; bt_hits0 = drive.d.cache_hits; bt_pcie0 = drive.d.pcie_experts;
                bt_stage_wait0.assign(stages.size() + 1, 0.0);
                bt_stage_pool0.assign(stages.size() + 1, 0.0);
                for (size_t k = 0; k <= stages.size(); ++k) {
                    bt_stage_wait0[k] = stage_verifier((int) k).ms_wait;
                    bt_stage_pool0[k] = stage_verifier((int) k).ms_pool;
                }
                bt_cpu_ent0 = drive.d.multi_entries; bt_off_ent0 = drive.d.offload_entries;
                bt_a_rounds0 = a_rounds; bt_a_swapped0 = a_swapped;
            }
            const Clock::time_point w0 = Clock::now();
            if (!ver.run_slot_rows(rows, S, tok, pos, win_pool_fn, win_pool_user, outb, err) || drive.d.failed) {
                std::printf("ERR %s\n", drive.d.failed && drive.d.fail ? drive.d.fail : err.c_str());
                return false;
            }
            const Clock::time_point w1 = Clock::now();

            struct AdaptRun {
                std::thread th;
                bool ok = true;
                ~AdaptRun() { if (th.joinable()) th.join(); }
            } adapt_run;
            if (!drive.d.usage.empty() && !ajob && !in_prompt_read && (++ba_window % o.adapt_every) == 0 && pending.empty())
                adapt_run.th = std::thread([&] { adapt_run.ok = adapt(); });

            std::vector<int> keep(bs.size(), 0);
            for (int a = 0; a < A; ++a) {
                const int b = active[a], i = first[a];
                const BSlot& sl = bs[(size_t) b];
                const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outb[i]) != o.eos_ids.end();
                keep[b] = batch_mtp && outb[i] == tok[i + 1] && !eos && !sl.stop &&
                          sl.produced + 2 <= sl.max_new && sl.p + 3 <= o.max_context ? 2 : 1;
            }
            if (!(batch_mtp ? ver.commit_slot_prefixes(keep.data(), err) : ver.commit_slots(err))) {
                std::printf("ERR %s\n", err.c_str());
                return false;
            }
            const Clock::time_point w2 = Clock::now();
            auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
            bt_run += msd(w0, w1);
            bt_commit += msd(w1, w2);
            ++bt_windows;
            for (int a = 0; a < A; ++a) {
                bt_rows += keep[active[a]];
                bt_accepted += keep[active[a]] - 1;
            }
            for (int t = 0; t < A; ++t) {
                const int b = active[t];
                BSlot& sl = bs[(size_t) b];
                bool nf = false;
                for (int r = first[t]; r < first[t] + (batch_mtp ? 2 : 1); ++r) nf = nf || ver.nonfinite_in(r);
                if (nf) {
                    std::fprintf(stderr, "hero batch: non-finite logits (#879) in slot %d at position %lld: it ends "
                                         "(BDONE nonfinite) and the next request reads its prompt from token 0\n", b,
                                 (long long) pos[first[t]]);
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                    std::printf("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms);
                    sl.active = false;
                    sl.cached = false;
                    sl.checks.clear();
                    nan_flush = true;
                    continue;
                }
                for (int j = 0; j < keep[b]; ++j) {
                    const int32_t y = outb[first[t] + j];
                    sl.ids.push_back(tok[first[t] + j]);
                    std::printf("BT %d %d\n", b, (int) y);
                    ++sl.produced;
                    const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                    const char* fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                    : sl.p + 2 > o.max_context ? "length" : nullptr;
                    if (fin != nullptr) {
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                        std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms);
                        sl.active = false;
                        sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
                        break;
                    }
                    sl.x = y;
                    sl.p += 1;
                }
                if (batch_mtp && sl.active) {

                    const hero::core::OnDevice on_slot_mtp(slot_mtp[(size_t) b]->device());
                    const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
                    if (cudaMemcpyAsync(slot_mtp_rows[(size_t) b].get(),
                                        ver.final_R_all() + (size_t) first[t] * stride,
                                        2 * stride * sizeof(float), cudaMemcpyDeviceToDevice,
                                        slot_mtp[(size_t) b]->stream()) != cudaSuccess ||
                        !slot_mtp[(size_t) b]->draft(2, outb + first[t], pos[first[t]], keep[b] - 1,
                                                    sl.draft.data(), err)) {
                        std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str());
                        return false;
                    }
                    sl.draft_ready = true;
                }
            }
            std::fflush(stdout);
            bt_emit += msd(w2, Clock::now());
            if (adapt_run.th.joinable()) {
                const Clock::time_point wa = Clock::now();
                adapt_run.th.join();
                if (!adapt_run.ok) {
                    std::printf("ERR an adaptive refill failed\n");
                    return false;
                }
                ++bt_adapt_rounds;
                bt_adapt_swaps += (int64_t) pending.size();
                apply_pending(true);
                bt_adapt_wait += msd(wa, Clock::now());
            }
            hero::core::progress().busy.store(was_busy);
            report_batch_window(S, A, !batch_on(), w0);
            if (!batch_on() && bt_windows > 0) {
                const double w = (double) bt_windows, wall = msd(bt_start, Clock::now());
                const double L = (double) g.n_layers;
                const double e_vram = (double) (drive.d.cache_hits - bt_hits0), e_pcie = (double) (drive.d.offload_entries - bt_off_ent0),
                             e_cpu = (double) (drive.d.multi_entries - bt_cpu_ent0);
                const double e_all = std::max(e_vram + e_pcie + e_cpu, 1.0);
                std::string per_stage;
                for (size_t k = 0; k <= stages.size(); ++k) {
                    char sb[96];
                    std::snprintf(sb, sizeof sb, "%sCUDA%d wait %.2f + pool %.2f", k == 0 ? "" : ", ", k == 0 ? 0 : stages[k - 1]->dev,
                                  (stage_verifier((int) k).ms_wait - bt_stage_wait0[k]) / w,
                                  (stage_verifier((int) k).ms_pool - bt_stage_pool0[k]) / w);
                    per_stage += sb;
                }
                char adapt_txt[160] = "";
                if (!drive.d.usage.empty() && ajob)
                    std::snprintf(adapt_txt, sizeof adapt_txt,
                                  "; adaptive tier (async): %lld rounds started, %lld experts swapped in",
                                  (long long) (a_rounds - bt_a_rounds0), (long long) (a_swapped - bt_a_swapped0));
                else if (!drive.d.usage.empty())
                    std::snprintf(adapt_txt, sizeof adapt_txt, "; adaptive tier: %lld rounds, %lld experts swapped in",
                                  (long long) bt_adapt_rounds, (long long) bt_adapt_swaps);
                std::fprintf(stderr, "hero batch: %lld windows, avg %.2f rows, %.2f ms/window = run %.2f (CUDA0 GPU-reach "
                                     "wait %.2f + CPU experts %.2f) + commit %.2f + emit %.2f + adapt wait %.2f; per stage "
                                     "(ms/window): %s; per layer-window: CPU experts %.2f, VRAM hits %.2f, PCIe %.2f; routed "
                                     "entries per window: VRAM %.1f (%.1f%%), PCIe %.1f (%.1f%%), CPU %.1f (%.1f%%)%s; %.1f rows/s "
                                     "over %.0f ms of wall time (admissions included)\n",
                             (long long) bt_windows, bt_rows / w, (bt_run + bt_commit + bt_emit + bt_adapt_wait) / w, bt_run / w,
                             (ver.ms_wait - bt_wait0) / w, (ver.ms_pool - bt_pool0) / w, bt_commit / w, bt_emit / w,
                             bt_adapt_wait / w, per_stage.c_str(),
                             (drive.d.multi_misses - bt_miss0) / (w * L), (drive.d.cache_hits - bt_hits0) / (w * L),
                             (drive.d.pcie_experts - bt_pcie0) / (w * L), e_vram / w, 100.0 * e_vram / e_all, e_pcie / w,
                             100.0 * e_pcie / e_all, e_cpu / w, 100.0 * e_cpu / e_all, adapt_txt,
                             1000.0 * bt_rows / std::max(wall, 1e-9), wall);
                for (size_t k = 0; k <= stages.size(); ++k) {
                    const std::string pr = (k == 0 ? ver : stages[k - 1]->ver).profile_report();
                    if (!pr.empty()) std::fprintf(stderr, "hero batch GPU stages, stage %zu (ms/window):%s\n", k + 1, pr.c_str());
                }
                if (batch_mtp)
                    std::fprintf(stderr, "hero batch: MTP proposals accepted %lld of %lld (%.1f%%)\n",
                                 (long long) bt_accepted, (long long) (bt_rows - bt_accepted),
                                 100.0 * (double) bt_accepted / (double) std::max<int64_t>(bt_rows - bt_accepted, 1));
                bt_run = bt_commit = bt_emit = bt_adapt_wait = 0;
                bt_windows = bt_rows = bt_tokens = bt_accepted = bt_adapt_rounds = bt_adapt_swaps = 0;
            }
            return true;
        };

        const int n_pipe = (int) stages.size() + 1;
        const bool piped = o.batch > 0 && o.batch_groups > 1 && n_pipe > 1;
        hero::core::StageInFlightSampler stage_in_flight(n_pipe, piped && batch_telemetry_enabled);
        const int GS = piped ? o.batch / o.batch_groups : o.batch;

        const int pmtp_rows_per_slot = 1 + pm_drafts;
        const int pmtp_rows_per_group = GS * pmtp_rows_per_slot;
        const bool pmtp = piped && piped_mtp && ver.deferred_commit_on() &&
                          pmtp_rows_per_group <= batch_max_t();
        if (piped && batch_mtp && !pmtp)
            std::fprintf(stderr,
                         "hero generate: WARNING: --batch-groups %d runs the pipelined path, which builds one row per slot: "
                         "--batch-mtp's per-slot MTP drafts do not run there (their drafters still hold VRAM, about 0.9 GB per "
                         "slot). Drop --batch-mtp, or use --batch-groups 1.\n", o.batch_groups);
        if (GS > hero::kernels::kVerifyMaxT && !batch_mtp) {

            std::fprintf(stderr, "hero generate: --batch %d in %d group%s: more than %d rows per window\n",
                         o.batch, std::max(o.batch_groups, 1), o.batch_groups > 1 ? "s" : "",
                         (int) hero::kernels::kVerifyMaxT);
            return 1;
        }
        struct PGroup {
            bool inflight = false;
            int stage = 0;
            int32_t tok[hero::kernels::kVerifyMaxT] = {};
            int64_t pos[hero::kernels::kVerifyMaxT] = {};
            int64_t since = 0;
            int S = 0;
            int active = 0;
            Clock::time_point started;

            int rows[hero::kernels::kVerifyMaxT] = {};
            int hbase = 0;
        };
        std::vector<PGroup> pg((size_t) (piped ? o.batch_groups : 0));
        std::vector<int> stage_group((size_t) n_pipe, -1);
        int64_t pipe_tick = 0, rr = 0;
        auto pipe_inflight = [&] { for (const PGroup& x : pg) if (x.inflight) return true; return false; };
        auto group_active = [&](int gi) {
            for (int t = 0; t < GS; ++t) if (bs[(size_t) (gi * GS + t)].active) return true;
            return false;
        };

        double line_drain_ms = 0.0, adm_drain_ms = 0.0;
        const char* rows_wait = nullptr;
        Clock::time_point rows_wait_t{};

        bool conc_serving = false;
        std::mutex bell_mu;
        std::condition_variable bell_cv;
        std::atomic<bool> bell_waiting{false};

        std::vector<char> pm_drafting(bs.size(), 0);
        std::vector<cudaEvent_t> pm_copied(pmtp ? bs.size() : 0, nullptr);
        if (pmtp) {
            const hero::core::OnDevice on_last(stage_verifier(n_pipe - 1).device());
            for (cudaEvent_t& e : pm_copied)
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: HERO_PIPED_MTP: event creation failed\n");
                    return 1;
                }
        }

        auto pmtp_poll_draft = [&](int b, bool wait) -> int {
            if (!pm_drafting[(size_t) b]) return 1;
            for (;;) {
                const int r = slot_mtp[(size_t) b]->chain_poll(err);
                if (r < 0) { std::printf("ERR batch MTP slot %d: %s\n", b, err.c_str()); return -1; }
                if (r == 1) break;
                if (!wait) return 0;
            }
            pm_drafting[(size_t) b] = 0;

            BSlot& sl = bs[(size_t) b];
            const int32_t* tok = slot_mtp[(size_t) b]->chain_tok();
            const float* prob = slot_mtp[(size_t) b]->chain_prob();
            sl.n_drafts = 1;
            sl.draft[0] = tok[0];
            while (sl.n_drafts < pm_drafts && prob[sl.n_drafts - 1] >= (float) o.spec_min_p) {
                sl.draft[(size_t) sl.n_drafts] = tok[sl.n_drafts];
                ++sl.n_drafts;
            }
            sl.draft_ready = true;
            return 1;
        };

        auto pmtp_verdict = [&](PGroup& G, hero::core::Verifier& vk, const int32_t* outb) -> bool {
            auto is_eos = [&](int32_t y) {
                return std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            };

            struct Blk { int b = 0, f = 0, n = 0, keep = 1; };
            std::vector<Blk> blks;
            std::vector<int> keep(bs.size(), 1);
            for (int t = 0; t < G.S;) {
                const int b = G.rows[t];
                const int f = t;
                while (t < G.S && G.rows[t] == b) ++t;
                BSlot& sl = bs[(size_t) b];

                Blk blk;
                blk.b = b;
                blk.f = f;
                blk.n = t - f;
                while (blk.keep < blk.n && !sl.stop && outb[f + blk.keep - 1] == G.tok[f + blk.keep] &&
                       !is_eos(outb[f + blk.keep - 1]))
                    ++blk.keep;
                keep[(size_t) b] = blk.keep;
                bt_accepted += blk.keep - 1;
                bt_tokens += blk.n - 1;
                blks.push_back(blk);
            }
            for (int k = 0; k < n_pipe; ++k)
                if (!stage_verifier(k).batch_commit_rows(G.rows, G.S, G.hbase, keep.data(), G.tok, G.pos, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return false;
                }

            for (int t = 0; t < G.S; ++t)
                if (vk.nonfinite_in(t)) {
                    const int b = G.rows[t];
                    BSlot& sl = bs[(size_t) b];
                    std::fprintf(stderr, "hero batch: non-finite logits (#879) in slot %d at position %lld: it ends (BDONE "
                                         "nonfinite) and the next request reads its prompt from token 0\n", b, (long long) sl.p);
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                    std::printf("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms);
                    sl.active = false;
                    sl.cached = false;
                    sl.draft_ready = false;
                    sl.checks.clear();
                    nan_flush = true;
                }
            for (const Blk& blk : blks) {
                BSlot& sl = bs[(size_t) blk.b];
                if (!sl.active) continue;
                for (int j = 0; j < blk.keep; ++j) {
                    const int32_t y = outb[blk.f + j];
                    std::printf("BT %d %d\n", blk.b, (int) y);
                    ++sl.produced;
                    ++bt_rows;
                    ++pipe_rows;
                    const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                    : sl.p + 2 > o.max_context ? "length" : nullptr;
                    sl.ids.push_back(G.tok[blk.f + j]);
                    if (fin != nullptr) {
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                        std::printf("BDONE %d %lld %s %.1f\n", blk.b, (long long) sl.produced, fin, ms);
                        sl.active = false;
                        sl.draft_ready = false;

                        sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
                        break;
                    }
                    sl.x = y;
                    sl.p += 1;
                }
            }

            const size_t stride = (size_t) g.hc * (size_t) g.n_embd;
            for (const Blk& blk : blks) {
                BSlot& sl = bs[(size_t) blk.b];
                if (!sl.active) continue;
                const hero::core::OnDevice on_slot_mtp(slot_mtp[(size_t) blk.b]->device());
                sl.draft_ready = false;
                const float* src = vk.final_R_all() + (size_t) blk.f * stride;
                if (cudaMemcpyAsync(slot_mtp_rows[(size_t) blk.b].get(), src, (size_t) blk.n * stride * sizeof(float),
                                    cudaMemcpyDeviceToDevice, vk.stream()) != cudaSuccess ||
                    cudaEventRecord(pm_copied[(size_t) blk.b], vk.stream()) != cudaSuccess ||
                    cudaStreamWaitEvent(slot_mtp[(size_t) blk.b]->stream(), pm_copied[(size_t) blk.b], 0) != cudaSuccess ||
                    !slot_mtp[(size_t) blk.b]->chain_launch(blk.n, outb + blk.f, G.pos[blk.f], blk.keep - 1, nullptr, 0,
                                                            pm_drafts, 0, err)) {
                    std::printf("ERR batch MTP slot %d: %s\n", blk.b,
                                err.empty() ? "the proposal's chain did not start" : err.c_str());
                    return false;
                }
                pm_drafting[(size_t) blk.b] = 1;
            }
            return true;
        };

        auto pmtp_settle = [&]() -> bool {
            if (!pmtp) return true;
            for (int b = 0; b < (int) bs.size(); ++b)
                if (pmtp_poll_draft(b, true) < 0) return false;
            for (int k = 0; k < n_pipe; ++k) {
                hero::core::Verifier& vk = stage_verifier(k);
                const hero::core::OnDevice on_k(vk.device());
                if (cudaStreamSynchronize(vk.stream()) != cudaSuccess) {
                    std::printf("ERR a pipelined commit failed on stage %d\n", k + 1);
                    return false;
                }
            }
            return true;
        };

        const int pipe_adapt_every = hero::program::batch_groups::pipe_adapt_every(std::getenv("HERO_PIPE_ADAPT_EVERY"));
        int64_t pa_windows = 0, pa_last = 0, pa_rounds = 0, pa_swaps = 0;
        double pa_ms = 0;
        auto pa_due = [&] {
            hero::program::batch_groups::PipeAdapt p;
            p.every = pipe_adapt_every;
            p.tier_on = !drive.d.usage.empty();
            p.async_tier = (bool) ajob;
            p.prompt_read = in_prompt_read;
            p.swaps_pending = !pending.empty();
            p.windows = pa_windows;
            p.last = pa_last;
            return hero::program::batch_groups::pipe_adapt_due(p);
        };

        auto pump = [&](bool may_start) -> bool {
            ++pipe_tick;
            if (bt_windows == 0 && !pipe_inflight()) {
                bt_start = Clock::now();
                bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
                bt_miss0 = drive.d.multi_misses; bt_hits0 = drive.d.cache_hits; bt_pcie0 = drive.d.pcie_experts;
            }
            for (int k = 0; k < n_pipe; ++k) {
                const int gi = stage_group[(size_t) k];
                if (gi < 0) continue;
                hero::core::Verifier& vk = stage_verifier(k);
                const int r = vk.batch_poll(win_pool_fn, win_pool_user, err);
                if (r < 0) { std::printf("ERR %s\n", err.c_str()); return false; }
                if (r == 0) continue;
                if (batch_telemetry_enabled) stage_in_flight.complete(k, Clock::now());
                stage_group[(size_t) k] = -1;
                PGroup& G = pg[(size_t) gi];
                if (k + 1 < n_pipe) { G.stage = k + 1; G.since = pipe_tick; continue; }

                const int32_t* outb = vk.batch_out();
                if (pmtp && !pmtp_verdict(G, vk, outb)) return false;
                for (int t = 0; t < G.S && !pmtp; ++t) {
                    BSlot& sl = bs[(size_t) (gi * GS + t)];
                    if (!sl.active) continue;
                    if (vk.nonfinite_in(t)) {
                        std::fprintf(stderr, "hero batch: non-finite logits (#879) in slot %d at position %lld: it "
                                             "ends (BDONE nonfinite) and the next request reads its prompt from token 0\n",
                                     gi * GS + t, (long long) sl.p);
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                        std::printf("BDONE %d %lld nonfinite %.1f\n", gi * GS + t, (long long) sl.produced, ms);
                        sl.active = false;
                        sl.cached = false;
                        sl.checks.clear();
                        nan_flush = true;
                        continue;
                    }
                    const int32_t y = outb[t];
                    std::printf("BT %d %d\n", gi * GS + t, (int) y);
                    ++sl.produced;
                    ++bt_rows;
                    ++pipe_rows;
                    const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                    const char* fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                    : sl.p + 2 > o.max_context ? "length" : nullptr;
                    sl.ids.push_back(sl.x);
                    if (fin != nullptr) {
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
                        std::printf("BDONE %d %lld %s %.1f\n", gi * GS + t, (long long) sl.produced, fin, ms);
                        sl.active = false;

                        sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted;
                    } else {
                        sl.x = y;
                        sl.p += 1;
                    }
                }
                std::fflush(stdout);
                if (rows_wait != nullptr) {
                    std::fprintf(stderr, "hero trace: first rows %.1f ms after %s\n",
                                 std::chrono::duration<double, std::milli>(Clock::now() - rows_wait_t).count(), rows_wait);
                    rows_wait = nullptr;
                }
                ++bt_windows;
                ++pa_windows;
                G.inflight = false;
                report_batch_window(G.S, G.active, !pipe_inflight() && !batch_on(), G.started);
            }

            for (int k = n_pipe - 1; k >= 0; --k) {
                if (stage_group[(size_t) k] >= 0) continue;
                int pick = -1;
                if (k > 0) {
                    for (int gi = 0; gi < (int) pg.size(); ++gi)
                        if (pg[(size_t) gi].inflight && pg[(size_t) gi].stage == k &&
                            (pick < 0 || pg[(size_t) gi].since < pg[(size_t) pick].since))
                            pick = gi;
                    if (pick < 0) continue;
                } else {
                    if (!may_start || pa_due()) continue;
                    for (int j = 0; j < (int) pg.size() && pick < 0; ++j) {
                        const int gi = (int) ((rr + j) % (int64_t) pg.size());
                        if (pg[(size_t) gi].inflight || !group_active(gi)) continue;
                        if (pmtp) {
                            bool ready = true;
                            for (int t = 0; t < GS; ++t) {
                                const int dr = pmtp_poll_draft(gi * GS + t, false);
                                if (dr < 0) return false;
                                if (dr == 0) { ready = false; break; }
                            }
                            if (!ready) continue;
                        }
                        pick = gi;
                    }
                    if (pick < 0) continue;
                    rr = pick + 1;
                    PGroup& G = pg[(size_t) pick];
                    G.S = 0;
                    if (pmtp) {
                        G.hbase = pmtp_rows_per_group * pick;
                        G.S = 0;
                        G.active = 0;
                        for (int t = 0; t < GS; ++t) {
                            const int b = pick * GS + t;
                            const BSlot& sl = bs[(size_t) b];
                            if (!sl.active) continue;
                            ++G.active;
                            G.rows[G.S] = b;
                            G.tok[G.S] = sl.x;
                            G.pos[G.S] = sl.p;
                            ++G.S;
                            int nd = sl.draft_ready && !sl.stop ? sl.n_drafts : 0;
                            nd = (int) std::min<int64_t>(nd, std::min<int64_t>(sl.max_new - sl.produced - 1,
                                                                                o.max_context - sl.p - 2));
                            for (int j = 0; j < nd; ++j) {
                                G.rows[G.S] = b;
                                G.tok[G.S] = sl.draft[(size_t) j];
                                G.pos[G.S] = sl.p + 1 + j;
                                ++G.S;
                            }
                        }
                        if (G.S == 0) { G.inflight = false; continue; }
                    } else {
                        G.active = 0;
                        for (int t = 0; t < GS; ++t) if (bs[(size_t) (pick * GS + t)].active) {
                            G.S = t + 1;
                            ++G.active;
                        }
                        for (int t = 0; t < G.S; ++t) {
                            BSlot& sl = bs[(size_t) (pick * GS + t)];
                            G.tok[t] = sl.active ? sl.x : 0;
                            G.pos[t] = sl.active ? sl.p : 0;
                            if (!sl.active) sl.cached = false;
                        }
                    }
                    G.inflight = true;
                    G.stage = 0;
                    if (batch_telemetry_enabled) G.started = Clock::now();

                    if (conc_serving && drive.d.failed) {
                        std::printf("ERR %s\n", drive.d.fail ? drive.d.fail : "the expert pool failed");
                        return false;
                    }
                    drive.d.failed = false;
                    apply_pending(false);
                }
                PGroup& G = pg[(size_t) pick];
                hero::core::progress().busy.store(true);
                if (batch_telemetry_enabled) stage_in_flight.launch(k, Clock::now());
                if (!(pmtp ? stage_verifier(k).batch_launch_rows(G.rows, G.S, G.hbase, G.tok, G.pos, err)
                           : stage_verifier(k).batch_launch(pick * GS, G.S, G.tok, G.pos, err))) {
                    std::printf("ERR %s\n", err.c_str());
                    return false;
                }
                stage_group[(size_t) k] = pick;
                if (conc_serving) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (bell_waiting.load(std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(bell_mu);
                        bell_cv.notify_one();
                    }
                }
            }
            if (drive.d.failed) { std::printf("ERR %s\n", drive.d.fail ? drive.d.fail : "the expert pool failed"); return false; }
            if (pa_due() && !pipe_inflight()) {
                if (pmtp && !pmtp_settle()) return false;
                const Clock::time_point ta = Clock::now();
                pa_last = pa_windows;
                if (!adapt()) {
                    std::printf("ERR an adaptive refill failed\n");
                    return false;
                }
                ++pa_rounds;
                pa_swaps += (int64_t) pending.size();
                apply_pending(true);
                pa_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            }
            if (batch_telemetry_enabled) {
                const auto sample = stage_in_flight.sample(Clock::now(), !pipe_inflight() && !batch_on());
                if (sample) {
                    std::printf("PSTAT %zu %lld", sample->in_flight_us.size(), (long long) sample->elapsed_us);
                    for (const int64_t busy : sample->in_flight_us) std::printf(" %lld", (long long) busy);
                    std::printf("\n");
                    std::fflush(stdout);
                }
            }

            if (pmtp && !pipe_inflight() && !batch_on() && !pmtp_settle()) return false;
            if (!pipe_inflight() && !batch_on() && bt_windows > 0) {
                const double w = (double) bt_windows, wall = std::chrono::duration<double, std::milli>(Clock::now() - bt_start).count();
                char pa_txt[160] = "";
                if (pipe_adapt_every > 0)
                    std::snprintf(pa_txt, sizeof pa_txt, "; adaptive tier (HERO_PIPE_ADAPT_EVERY): %lld rounds, %lld experts "
                                  "swapped in, %.0f ms", (long long) pa_rounds, (long long) pa_swaps, pa_ms);
                std::fprintf(stderr, "hero batch (pipelined, %d groups of %d): %lld group-steps, %lld rows in %.0f ms = "
                                     "%.1f rows/s (admissions included)%s", o.batch_groups, GS, (long long) bt_windows,
                             (long long) bt_rows, wall, 1000.0 * bt_rows / std::max(wall, 1e-9), pa_txt);
                if (pmtp)
                    std::fprintf(stderr, " (%lld of %lld MTP proposals kept)", (long long) bt_accepted, (long long) bt_tokens);
                std::fprintf(stderr, "\n");
                pa_rounds = pa_swaps = 0;
                pa_ms = 0;
                for (int k = 0; k < n_pipe; ++k) {
                    const std::string pr = stage_verifier(k).profile_report();
                    if (!pr.empty()) std::fprintf(stderr, "hero batch GPU stages, stage %d (ms/window):%s\n", k + 1, pr.c_str());
                }
                bt_windows = bt_rows = bt_tokens = bt_accepted = 0;

                if (!in_prompt_read) hero::core::progress().busy.store(false);
            }
            return true;
        };
        auto pipe_drain = [&]() -> bool {
            while (pipe_inflight())
                if (!pump(false)) return false;
            return pmtp_settle();
        };
        for (;;) {
            line_drain_ms = 0.0;
            if (batch_on() || (piped && pipe_inflight())) {
                if (!try_next_line(line)) {
                    if (!(piped ? pump(true) : batch_step())) return 1;
                    continue;
                }

                if (piped && line.rfind("BSTOP ", 0) != 0 &&
                    !(pipe_byield_nodrain_env() && line.rfind("BYIELD", 0) == 0)) {
                    const int in_flight = trace ? (int) std::count_if(pg.begin(), pg.end(), [](const PGroup& G) {
                                                      return G.inflight; }) : 0;
                    const auto td = Clock::now();
                    if (!pipe_drain()) return 1;
                    if (trace) {
                        line_drain_ms = std::chrono::duration<double, std::milli>(Clock::now() - td).count();
                        std::fprintf(stderr, "hero trace: drain for %.*s: %d groups in flight, %.1f ms\n",
                                     (int) std::min(line.find(' '), line.size()), line.c_str(), in_flight, line_drain_ms);
                        const bool timed = in_flight > 0 && line.rfind("BYIELD", 0) == 0;
                        rows_wait = timed ? "the drain for BYIELD started" : nullptr;
                        rows_wait_t = td;
                        std::fflush(stderr);
                    }
                }
            } else if (!next_line(line)) {
                break;
            }

            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                continue;
            }
            if (line.rfind("BYIELD", 0) == 0) {
                if (trace && piped)
                    std::fprintf(stderr, "hero trace: BYIELD dropped, %d groups in flight\n",
                                 (int) std::count_if(pg.begin(), pg.end(), [](const PGroup& G) { return G.inflight; }));
                continue;
            }
            if (line.rfind("VRAM", 0) == 0) {
                std::string verr;
                if (batch_on()) verr = "VRAM: not while batch slots are decoding";
                else vram_command(line, verr);
                if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
                std::fflush(stdout);
                continue;
            }

            if (!adapt_tick(true)) {
                std::printf("ERR an adaptive refill failed\n");
                return 1;
            }
            admit_slot = -1;
            if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
                const bool bimg = line.rfind("BGENI ", 0) == 0;
                char* e1 = nullptr;
                const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
                char* e2 = nullptr;
                const long long mn = std::strtoll(e1, &e2, 10);
                if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
                    std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", o.batch);
                    std::fflush(stdout);
                    continue;
                }
                admit_slot = (int) b;
                admit_max_new = mn;
                adm_drain_ms = line_drain_ms;
                line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;
            }

            if (!heat.empty() && line != "QUIT" && o.expert_profile_save_min > 0 &&
                Clock::now() - profile_saved_at >= std::chrono::duration<double>(o.expert_profile_save_min * 60.0))
                save_profile("periodic");
            if (line == "QUIT") break;

            struct BusyScope {
                BusyScope() {
                    hero::core::progress().allow_until_ms.store(0);
                    hero::core::progress().busy.store(true);
                    hero::core::progress_at("request");
                }
                ~BusyScope() {
                    hero::core::progress().busy.store(false);
                    hero::core::progress().allow_until_ms.store(0);
                    hero::core::progress_at("idle");
                }
            } busy_scope;
            {

                size_t vf_b = 0, vt_b = 0;
                if (cudaMemGetInfo(&vf_b, &vt_b) == cudaSuccess) {
                    const int64_t vf = (int64_t) (vf_b >> 20);
                    g_req_vram_free_mib.store(vf);
                    static int64_t low_said_at = INT64_MAX;
                    if (vf < kVramSafeMib && vf + 128 <= low_said_at) {
                        low_said_at = vf;
                        std::fprintf(stderr, "hero serve: WARNING: only %lld MiB of VRAM free at the start of this request "
                                             "(below %lld MiB): when the card is this full the driver can page GPU memory "
                                             "to system RAM, decode falls to a few tok/s and a window may never finish "
                                             "(#2065). Add --vram-reserve-mib %lld to the config's args, or lower "
                                             "--max-context / --batch\n", (long long) vf, (long long) kVramSafeMib,
                                     (long long) ((o.vram_reserve_mib + (kVramSafeMib - vf) + 63) / 64 * 64));
                    }
                }
            }
            stop_req.store(false);
            err.clear();

            if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
                const bool save = line[0] == 'S';
                const std::string path = line.substr(save ? 5 : 8);
                const auto t0 = Clock::now();
                auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
                auto refuse = [&](const std::string& why, hero::core::SessionError kind = hero::core::SessionError::invalid,
                                  bool published = false) {
                    std::fprintf(stderr, "hero serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(),
                                 why.c_str());
                    std::string one = why;
                    for (char& c : one) if (c == '\n' || c == '\r') c = ' ';
                    std::printf("SERR %s %d %s\n", hero::core::session_error_name(kind), published ? 1 : 0, one.c_str());
                    std::fflush(stdout);
                    err.clear();
                };
                auto moving = [&](uint64_t done, uint64_t total) {
                    hero::core::progress_at(save ? "writing a session file, MiB" : "reading a session file, MiB",
                                              (int64_t) (done >> 20));
                    hero::core::progress_allow(0);
                    std::printf("SESSION %llu %llu\n", (unsigned long long) done, (unsigned long long) total);
                    std::fflush(stdout);
                };

                auto blocking = [&](const char* phase, uint64_t bytes) {
                    const int64_t s = hero::core::session_phase_limit_s(bytes);
                    hero::core::progress_at(phase);
                    hero::core::progress_allow(s);
                    std::printf("SWAIT %s %lld\n", phase, (long long) s);
                    std::fflush(stdout);
                };
                hero::core::progress_at(save ? "saving a session" : "restoring a session");

                hero::core::conversation_checkpoint_join(nullptr);
                hero::core::conversation_park_join();
                if (path.empty()) { refuse("missing path"); continue; }
                if (!stages.empty() || multi_gpu) { refuse("session files do not support --layer-split"); continue; }
                if (o.peer_device >= 1) { refuse("session files do not support --peer-device"); continue; }
                if (o.batch > 0) { refuse("session files do not support --batch (parallel requests)"); continue; }
                if (o.prompt_cache <= 0) { refuse("session files need --prompt-cache > 0"); continue; }
                if (!ver.wait_commit(err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                hero::core::SessionFileIdentity id;
                try {
                    if (!session_identity(id, err, [&] { blocking("fingerprint", 2u << 20); })) {
                        refuse(err, hero::core::SessionError::io);
                        continue;
                    }
                } catch (const std::bad_alloc&) {
                    refuse("session identity: out of memory", hero::core::SessionError::memory);
                    continue;
                } catch (const std::exception& e) {
                    refuse(std::string("session identity: ") + e.what(), hero::core::SessionError::io);
                    continue;
                }
                if (save) {
                    if (!live_ok || live.empty()) { refuse("no complete session to save"); continue; }
                    size_t bytes = 0, kept = 0;
                    double capture_ms = 0;
                    try {

                        hero::core::SessionSaveLive sl;
                        {
                            hero::core::ConversationStateSizes z;
                            std::string why;
                            uint64_t state = UINT64_MAX;
                            if (hero::core::conversation_session_sizes(g, ss, z, why)) {
                                const uint64_t q = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0);
                                const uint64_t per = (uint64_t) z.tail + z.dead + z.block_pos;
                                if (q == 0 || per <= (UINT64_MAX - z.gdn - z.ple) / q) state = z.gdn + z.ple + q * per;
                            }
                            sl.state_bytes = state;
                            sl.tokens = live.size();
                            sl.images = live_imgs.size();
                            sl.kv_layers = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0) + 1;
                        }
                        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                        if (o.session_save_reclaim) {
                            const auto freed = hero::core::session_save_reclaim(
                                checks, conversations, sl, floor, hero::core::available_host_bytes);
                            if (freed.bytes || freed.checkpoints || freed.parked) {

                                if (tail_ckpt_len >= 0 && std::none_of(checks.begin(), checks.end(), [&](const auto& c) {
                                        return int64_t(c.ids.size()) == tail_ckpt_len;
                                    })) tail_ckpt_len = -1;
                                std::fprintf(stderr, "hero serve: save reclaimed %zu checkpoints, %zu parked, "
                                                     "%zu host bytes; checking RAM again\n",
                                             freed.checkpoints, freed.parked, freed.bytes);
                            }
                        }
                        auto admit = [&](uint64_t need, std::string& why) {
                            const auto mem = hero::core::sample_host_memory();
                            const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                            if (hero::core::conversation_memory_admit(avail, need, floor)) return true;
                            why = "not enough RAM to save the session (" +
                                  (need == UINT64_MAX ? std::string("unknown") : std::to_string(need >> 20)) +
                                  " MiB plus a floor of " + std::to_string((long long) o.conversation_cache_min_free_mib) +
                                  " MiB needed, " + ram_note(mem) + ")";
                            return false;
                        };
                        std::vector<ConvCheckpoint> disk_checks;
                        std::string why;
                        if (!hero::core::session_save_checkpoints(checks, sl, admit, disk_checks, why)) {
                            refuse(why, hero::core::SessionError::memory);
                            continue;
                        }
                        kept = disk_checks.size();
                        const hero::core::ConversationView view{live, live_imgs, disk_checks, cvec_cached};
                        hero::core::SavedConversation meta;
                        std::vector<hero::core::SessionKvSource> sources;

                        blocking("capture", sl.state_bytes == UINT64_MAX ? 0 : sl.state_bytes);
                        if (!hero::core::conversation_snapshot_sources(meta, sources, view, ss, g, mtp.kv_state(),
                                                                         err)) {
                            refuse(err, hero::core::SessionError::io);
                            continue;
                        }
                        capture_ms = ms();
                        hero::core::SessionWriteOptions wo;
                        wo.min_free_bytes = (uint64_t) o.session_min_free_mib << 20;
                        wo.progress = moving;
                        wo.phase = blocking;
                        hero::core::SessionStatus st;
                        if (!hero::core::session_file_write(path, meta, sources, id, bytes, err, wo, &st)) {
                            refuse(err, st.error, st.published);
                            continue;
                        }
                        if (st.dir_flush_unsupported)
                            std::fprintf(stderr, "hero serve: session saved to %s; this filesystem cannot flush a "
                                                 "folder, so the new name is not flushed\n", path.c_str());
                    } catch (const std::bad_alloc&) {
                        refuse("not enough RAM to save the session", hero::core::SessionError::memory);
                        continue;
                    }
                    std::fprintf(stderr, "hero serve: session saved %zu tokens, %zu of %zu checkpoints, %zu bytes to %s "
                                 "in %.1f ms (state %.1f ms)\n", live.size(), kept, checks.size(), bytes,
                                 path.c_str(), ms(), capture_ms);
                    std::printf("SAVED %zu %zu %.1f\n", live.size(), bytes, ms());
                } else {
                    hero::core::SavedConversation image;
                    size_t bytes = 0;
                    try {

                        hero::core::SessionReadLimits limits;
                        limits.progress = moving;
                        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                        limits.admit = [floor, &o](uint64_t need, std::string& why) {
                            const auto mem = hero::core::sample_host_memory();
                            const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                            if (hero::core::conversation_memory_admit(avail, need, floor)) return true;
                            why = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                                  std::to_string((long long) o.conversation_cache_min_free_mib) + " MiB needed, " +
                                  ram_note(mem) + ")";
                            return false;
                        };
                        if (!hero::core::conversation_session_read_limits(
                                limits, ss, g, mtp.kv_state(), (uint64_t) o.max_context,
                                (uint64_t) std::max(o.prompt_cache, 1), err)) {
                            refuse(err, hero::core::SessionError::io);
                            continue;
                        }
                        hero::core::SessionStatus st;
                        if (!hero::core::session_file_read(path, id, image, bytes, err, limits, &st)) {
                            refuse(err, st.error);
                            continue;
                        }
                    } catch (const std::bad_alloc&) {
                        refuse("not enough RAM to read the session", hero::core::SessionError::memory);
                        continue;
                    }
                    const double read_ms = ms();

                    blocking("validate", bytes);
                    if (!hero::core::conversation_snapshot_validate(image, ss, g, mtp.kv_state(), err)) {
                        refuse(err);
                        continue;
                    }

                    if (!kvg_ensure((int64_t) image.live.ids.size() + 256, adapt_quiesce)) {
                        refuse("the K/V cannot grow to the saved conversation: no VRAM is left", hero::core::SessionError::memory);
                        continue;
                    }
                    conversations.take_reuse();
                    live_ok = false;

                    blocking("transfer", bytes);
                    if (hero::core::conversation_snapshot_restore(image, ss, g, mtp.kv_state(), err) !=
                        hero::core::ConversationRestore::restored) {

                        std::fprintf(stderr, "hero serve: session restore %s: transfer failed: %s\n", path.c_str(),
                                     err.c_str());
                        std::printf("FATAL restoring the session file failed after the device state was changed: %s\n",
                                    err.c_str());
                        std::fflush(stdout);
                        return 1;
                    }
                    live = std::move(image.live.ids);
                    live_imgs = std::move(image.live.imgs);
                    checks = std::move(image.checkpoints);
                    for (const ConvCheckpoint& c : checks) check_clock = std::max(check_clock, c.used);
                    cvec_cached = image.cvec;
                    live_ok = true;
                    if (nan_flush) {
                        nan_flush = false;
                        const size_t n_parked = conversations.clear();
                        std::fprintf(stderr, "hero serve: after non-finite logits (#879): the restored session "
                                             "replaces the live one; dropped %zu parked conversation%s\n", n_parked,
                                     n_parked == 1 ? "" : "s");
                    }
                    std::fprintf(stderr, "hero serve: session restored %zu tokens, %zu checkpoints, %zu bytes from %s "
                                 "in %.1f ms (read+check %.1f ms)\n", live.size(), checks.size(), bytes, path.c_str(),
                                 ms(), read_ms);
                    std::printf("RESTORED %zu %zu %.1f\n", live.size(), bytes, ms());
                }
                std::fflush(stdout);
                continue;
            }
            const bool geni = line.rfind("GENI ", 0) == 0;
            if (!geni && line.rfind("GEN ", 0) != 0) {
                std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
                continue;
            }
            char* endp = nullptr;
            const long long max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);

            float req_temperature = 0.0f, req_top_p = 1.0f;
            int req_top_k = 20;
            unsigned long long req_seed = 0;
            float req_min_p = 0.0f, req_penalty_repeat = 1.0f, req_penalty_freq = 0.0f, req_penalty_present = 0.0f;
            int req_penalty_last_n = 0;
            std::string req_bias_text;
            bool req_bias_present = false;
            int req_cvec = 1;

            int req_logprobs = -1;

            std::vector<int32_t> req_allowed;

            int req_ckpt = 1;

            bool req_prefill_only = false;

            int64_t req_pin = 0;

            double req_pcie_frac = o.pcie_frac, req_spec_min_p = o.spec_min_p;
            double req_pipe = -1.0;
            int req_aux_cpus = -1;

            std::vector<uint64_t> req_img_keys;
            bool req_pcie_set = false;
            if (endp != nullptr) {

                for (;;) {
                    while (*endp == ' ') ++endp;
                    const char* start = endp;
                    while (*endp != '\0' && *endp != ' ') ++endp;
                    if (endp == start) break;
                    const std::string tok(start, (size_t) (endp - start));
                    const size_t eq = tok.find('=');
                    if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
                    const std::string key = tok.substr(0, eq);
                    const float fv = std::strtof(tok.c_str() + eq + 1, nullptr);
                    if (key == "logit_bias") { req_bias_text = tok.substr(eq + 1); req_bias_present = true; }
                    else if (key == "cvec") req_cvec = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "ckpt") req_ckpt = std::atoi(tok.c_str() + eq + 1) != 0;
                    else if (key == "prefill") req_prefill_only = std::atoi(tok.c_str() + eq + 1) != 0;
                    else if (key == "pin") req_pin = std::max<long long>(0, std::atoll(tok.c_str() + eq + 1));
                    else if (key == "temperature") req_temperature = fv;
                    else if (key == "top_p") req_top_p = fv;
                    else if (key == "top_k") req_top_k = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "logprobs") req_logprobs = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "allowed") {
                        const std::string csv = tok.substr(eq + 1);
                        size_t p = 0;
                        while (p < csv.size()) {
                            const size_t c = csv.find(",", p);
                            const std::string one = csv.substr(p, c == std::string::npos ? std::string::npos : c - p);
                            if (!one.empty()) req_allowed.push_back((int32_t) std::atoi(one.c_str()));
                            if (c == std::string::npos) break;
                            p = c + 1;
                        }
                    }
                    else if (key == "min_p") req_min_p = fv;
                    else if (key == "penalty_last_n") req_penalty_last_n = std::atoi(tok.c_str() + eq + 1);
                    else if (key == "penalty_repeat") req_penalty_repeat = fv;
                    else if (key == "penalty_freq") req_penalty_freq = fv;
                    else if (key == "penalty_present") req_penalty_present = fv;
                    else if (key == "seed") req_seed = std::strtoull(tok.c_str() + eq + 1, nullptr, 10);
                    else if (key == "pcie_frac") { req_pcie_frac = std::clamp((double) fv, 0.0, 1.0); req_pcie_set = true; }
                    else if (key == "spec_min_p") req_spec_min_p = std::clamp((double) fv, 0.0, 1.0);
                    else if (key == "pipe") req_pipe = std::max(0.0, (double) fv);
                    else if (key == "aux_cpus") req_aux_cpus = std::atoi(tok.c_str() + eq + 1) != 0 ? 1 : 0;
                    else if (key == "img_keys") {
                        req_img_keys.clear();
                        const char* q = tok.c_str() + eq + 1;
                        while (*q != '\0') {
                            char* qe = nullptr;
                            const unsigned long long v = std::strtoull(q, &qe, 16);
                            if (qe == q) { req_img_keys.clear(); break; }
                            req_img_keys.push_back((uint64_t) v);
                            q = *qe == ',' ? qe + 1 : qe;
                            if (*qe != ',' && *qe != '\0') { req_img_keys.clear(); break; }
                        }
                    }

                }
            }
            if (profile_text && req_pcie_set) {
                std::printf("ERR pcie_frac cannot override FULCRUM_PROFILE\n");
                continue;
            }
            hero::prefill::Prefill::set_pipe_request(req_pipe);
            std::vector<float> req_bias;
            std::string bias_error;
            if (req_bias_present && (o.batch > 0 ||
                !hero::core::parse_logit_bias(req_bias_text, (int) n_vocab, req_bias, bias_error))) {
                std::printf("ERR logit_bias: %s\n", o.batch > 0 ? "continuous batching is not supported" : bias_error.c_str());
                continue;
            }
            std::string emb_path;
            if (geni && endp != nullptr) {
                while (*endp == ' ') ++endp;
                char* gap = std::strchr(endp, ' ');
                if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
            }
            std::vector<int64_t> ids;
            std::string pe;
            if ((max_new < 1 && !(max_new == 0 && req_prefill_only)) || (req_prefill_only && max_new != 0) || endp == nullptr ||
                (geni && emb_path.empty()) || !parse_i64_list(endp, ids, pe)) {
                std::printf("ERR bad request: %s\n", pe.empty() ? "max_new" : pe.c_str());
                continue;
            }
            const int64_t n = (int64_t) ids.size();
            if (req_prefill_only && (geni || o.batch > 0 || n < 2)) {
                std::printf("ERR prefill=1 needs a text prompt of at least 2 tokens and no --batch\n");
                continue;
            }
            req_imgs.clear();
            if (geni && !o.vision) { std::printf("ERR this engine was started without --vision\n"); continue; }
            if (geni || !mrope_identity) {

                std::string ve;
                row_ptr.assign((size_t) n, nullptr);
                const int64_t cells = (int64_t) mrope_host.size() / 3;
                auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                    mrope_host[(size_t) c * 3] = (int32_t) t;
                    mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                    mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
                };
                if (!geni) {
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                } else {
                    struct Img { int64_t n, nx, ny; size_t off; };
                    std::vector<Img> imgs;
                    img_rows.clear();
                    std::FILE* f = std::fopen(emb_path.c_str(), "rb");
                    if (!f) ve = "cannot open " + emb_path;
                    while (f && ve.empty()) {
                        int32_t hdr[5];
                        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                        if (got == 0) break;
                        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) g.n_embd) {
                            ve = "bad embeddings file (expected hero-vision records of width " +
                                 std::to_string((long long) g.n_embd) + ")";
                            break;
                        }
                        const size_t off = img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                        img_rows.resize(off + cnt);
                        if (std::fread(img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
                        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
                    }
                    if (f) std::fclose(f);
                    int64_t p = 0, i = 0;
                    size_t k = 0;
                    while (ve.empty() && i < n) {
                        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
                        if (k >= imgs.size()) { ve = "the prompt has more images than the embeddings file"; break; }
                        const Img& im = imgs[k++];
                        {
                            const int64_t grid[3] = {im.n, im.nx, im.ny};
                            uint64_t h = fnv1a(grid, sizeof grid);
                            if (req_img_keys.size() == imgs.size())
                                h = fnv1a(&req_img_keys[k - 1], sizeof(uint64_t), h);
                            else
                                h = fnv1a(img_rows.data() + im.off, (size_t) im.n * (size_t) g.n_embd * sizeof(float), h);
                            req_imgs.push_back({i, h});
                        }
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j)
                            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                                ve = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                                     " rows but fewer <|image_pad|> tokens";
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
                            const int64_t y = j / im.nx, x = j % im.nx;
                            put(i + j, p, p + y, p + x);
                            row_ptr[(size_t) (i + j)] = img_rows.data() + im.off + (size_t) j * (size_t) g.n_embd;
                        }
                        i += im.n;
                        p += std::max(im.nx, im.ny);
                    }
                    if (ve.empty() && k != imgs.size()) ve = "the embeddings file has more images than the prompt";
                    if (ve.empty() && n > 0 && ids[(size_t) (n - 1)] == kImagePad) ve = "the prompt cannot end in an image";
                    for (int64_t c = n; ve.empty() && c < cells; ++c) put(c, p + (c - n), p + (c - n), p + (c - n));
                }
                tr("positions built", (long long) img_rows.size());
                cudaDeviceSynchronize();
                tr("device idle");

                auto upload_mrope = [&]() -> bool {
                    bool ok = cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice) == cudaSuccess;
                    for (auto& st : stages) {
                        const hero::core::OnDevice on(st->dev);
                        cudaDeviceSynchronize();
                        ok = ok && cudaMemcpy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                              cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    return ok;
                };
                if (ve.empty() && !upload_mrope()) ve = "the image position upload failed";
                if (!ve.empty()) {

                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                    upload_mrope();
                    mrope_identity = true;
                    std::printf("ERR %s\n", ve.c_str());
                    std::fflush(stdout);
                    continue;
                }
                mrope_identity = !geni;
            }
            sp.embd_rows = geni ? row_ptr.data() : nullptr;
            if (n + max_new + 8 > o.max_context) {
                std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%lld)\n", (long long) n,
                            (long long) max_new, (long long) o.max_context);
                continue;
            }
            bool bad = false;
            for (int64_t t : ids) bad = bad || t < 0 || t >= n_vocab;
            if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); continue; }
            std::array<int64_t, 3> remote_before{};
            std::array<int64_t, 3> launches_before{};
            std::array<uint64_t, 3> compact_before{}, full_before{};

            std::array<double, 3> begin_before{}, wait_before{};
            for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
            {
                remote_before[(size_t) r] = remote_experts[(size_t) r].computed();
                launches_before[(size_t) r] = remote_experts[(size_t) r].launched_layers();
                compact_before[(size_t) r] = remote_experts[(size_t) r].returned_bytes();
                full_before[(size_t) r] = remote_experts[(size_t) r].full_row_bytes();
                begin_before[(size_t) r] = remote_experts[(size_t) r].ms_begin();
                wait_before[(size_t) r] = remote_experts[(size_t) r].ms_wait();
            }
            cur = ids;
            const Clock::time_point r0 = Clock::now();
            tr("r0");
            hero::core::conversation_checkpoint_join(nullptr);
            const int64_t streamed0 = sp.chain_experts_streamed();

            auto starts_with = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) -> bool {
                const int64_t L = (int64_t) pre.size();
                if (L < 1 || L > n - 1) return false;
                for (int64_t i = 0; i < L; ++i)
                    if ((int32_t) ids[(size_t) i] != pre[(size_t) i]) return false;
                return imgs_below(req_imgs, L) == pre_imgs;
            };
            const bool want_cvec = hero::kernels::cvec().loaded() ? req_cvec != 0 : true;

            if (!ver.wait_commit(err)) {
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            if (o.prefill_head_alias && native_head.loaded()) {
                const auto head_t0 = Clock::now();
                native_head.unload();
                sp.reset();
                if (init_prompt_paths() != 0) {
                    std::printf("ERR rebuilding the head-alias prompt path failed: %s\n", err.c_str());
                    return 1;
                }
                std::fprintf(stderr, "hero serve: --prefill-head-alias: prompt workspace rebuilt in %.1f ms\n",
                             std::chrono::duration<double, std::milli>(Clock::now() - head_t0).count());
            }
            auto kv_quiesce = adapt_quiesce;
            if (kvg.on) {

                if (!kvg_ensure(n + 256, kv_quiesce)) {
                    std::printf("ERR the K/V cannot grow to this prompt: no VRAM is left\n");
                    std::fflush(stdout);
                    return 1;
                }
            }
            nf_hit = false;

            if (nan_flush) {
                nan_flush = false;
                if (nf_prompt_windows) {
                    nf_prompt_windows = false;
                    short_read_off_once = o.short_read > 0;
                }
                const size_t n_checks = checks.size();
                live_ok = false;
                checks.clear();
                tail_ckpt_len = -1;
                const size_t n_parked = conversations.clear();
                size_t n_slots = 0, n_running = 0;
                for (BSlot& sl : bs)
                    if (sl.active) {
                        sl.tainted = true;
                        ++n_running;

                        if (slot_ckpt_move_env()) {
                            if (ckpt_pool.on())
                                for (ConvCheckpoint& c : sl.checks) ckpt_pool.give(std::move(c));
                            sl.checks.clear();
                        }
                    } else if (sl.cached) {
                        sl.cached = false;
                        sl.partial = false;
                        sl.checks.clear();
                        ++n_slots;
                    }
                std::fprintf(stderr, "hero serve: after non-finite logits (#879): dropped the live session, %zu "
                                     "checkpoint%s, %zu parked conversation%s and %zu idle slot%s (%zu running slot%s "
                                     "not kept after their reply); reading this prompt from token 0\n", n_checks,
                             n_checks == 1 ? "" : "s", n_parked, n_parked == 1 ? "" : "s", n_slots,
                             n_slots == 1 ? "" : "s", n_running, n_running == 1 ? "" : "s");
            }
            int64_t resume = 0;
            bool from_live = false;
            if (o.prompt_cache > 0 && want_cvec == cvec_cached) {
                if (live_ok && starts_with(live, live_imgs)) { resume = (int64_t) live.size(); from_live = true; }
                for (const ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                        resume = (int64_t) c.ids.size();
                        from_live = false;
                    }
            }

            int lent_slot = -1;
            int64_t moved_in = -1;
            if (slot_ckpt_move_env() && o.prompt_cache > 0 && want_cvec == cvec_cached && live_ok)
                for (int b = 0; b < (int) bs.size(); ++b) {
                    if (bs[(size_t) b].cvec != cvec_cached || bs[(size_t) b].tainted) continue;
                    for (const ConvCheckpoint& c : bs[(size_t) b].checks) {
                        const int64_t L = (int64_t) c.ids.size();
                        if (L > resume && L <= (int64_t) live.size() && starts_with(c.ids, c.imgs) &&
                            std::equal(c.ids.begin(), c.ids.end(), live.begin()) && imgs_below(live_imgs, L) == c.imgs) {
                            resume = L;
                            from_live = false;
                            lent_slot = b;
                        }
                    }
                }

            int slot_source = -1;
            int64_t slot_tokens = 0;
            bool resumed_from0 = false;

            ConvCheckpoint::PromptPlan resume_plan;
            int64_t resume_plan_at = -1, resume_plan_end = -1;
            const ConvCheckpoint* slot_ck = nullptr;
            if (o.prompt_cache > 0 && req_imgs.empty())
                for (int b = 0; b < (int) bs.size(); ++b) {
                    const BSlot& sl = bs[(size_t) b];
                    const bool idle_source = !sl.active && sl.cached;

                    const bool active_source = sl.active && !sl.tainted && slot_ckpt_move_env() &&
                                               (!use_mtp || batch_mtp || admit_slot >= 0);
                    if (sl.cvec != want_cvec || !(idle_source || active_source)) continue;
                    if (idle_source && (int64_t) sl.ids.size() > std::max(resume, slot_tokens) && starts_with(sl.ids, {})) {
                        slot_source = b;
                        slot_tokens = (int64_t) sl.ids.size();
                        slot_ck = nullptr;
                    }
                    for (const ConvCheckpoint& c : sl.checks)
                        if ((int64_t) c.ids.size() > std::max(resume, slot_tokens) && starts_with(c.ids, c.imgs)) {
                            slot_source = b;
                            slot_tokens = (int64_t) c.ids.size();
                            slot_ck = &c;
                        }
                }

            if (o.prompt_cache > 0 && !req_imgs.empty()) {
                int64_t deep = 0;
                const std::vector<ImgKey>* deep_imgs = nullptr;
                auto tokens_match = [&](const std::vector<int32_t>& pre) {
                    const int64_t L = (int64_t) pre.size();
                    if (L < 1 || L > n - 1) return false;
                    for (int64_t i = 0; i < L; ++i)
                        if ((int32_t) ids[(size_t) i] != pre[(size_t) i]) return false;
                    return true;
                };
                auto consider = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
                    if ((int64_t) pre.size() > std::max(deep, resume) && tokens_match(pre) &&
                        imgs_below(req_imgs, (int64_t) pre.size()) != pre_imgs) {
                        deep = (int64_t) pre.size();
                        deep_imgs = &pre_imgs;
                    }
                };
                if (live_ok) consider(live, live_imgs);
                for (const ConvCheckpoint& c : checks) consider(c.ids, c.imgs);
                if (deep_imgs != nullptr) {
                    const std::vector<ImgKey> now = imgs_below(req_imgs, deep);
                    size_t k = 0;
                    while (k < now.size() && k < deep_imgs->size() && now[k] == (*deep_imgs)[k]) ++k;
                    std::fprintf(stderr, "hero serve: conversation cache: the state at %lld tokens has this prompt's "
                                         "tokens but picture %zu (at token %lld) is not the same as when it was saved "
                                         "(its embeddings changed): it cannot be reused (#2228)\n", (long long) deep,
                                 k + 1, (long long) (k < now.size() ? now[k].start : -1));
                }
            }
            const auto parked = conversations.best(ids, req_imgs, want_cvec);
            std::optional<hero::core::SavedConversation> incoming;

            bool borrow = stages.empty() && parked.tokens > std::max(resume, slot_tokens) &&
                          conversations.borrows(parked);
            if (parked.tokens > std::max(resume, slot_tokens) && !borrow)
                incoming.emplace(conversations.take(parked.index));
            if (incoming || borrow) slot_source = -1;

            if (incoming && incoming->stage_images.size() != stages.size()) {
                std::fprintf(stderr, "hero serve: conversation cache: discard snapshot (stage count)\n");
                incoming.reset();
            }
            if (incoming) for (size_t i = 0; i < stages.size(); ++i) {
                const hero::core::OnDevice on(stages[i]->dev);
                if (!hero::core::conversation_snapshot_validate(incoming->stage_images[i], stages[i]->ss, g,
                        use_mtp && !mtp_first && i + 1 == stages.size() ? &mtp.kv_state() : nullptr, err)) {
                    std::fprintf(stderr, "hero serve: conversation cache: discard invalid stage snapshot (%s)\n",
                                 err.c_str());
                    incoming.reset();
                    err.clear();
                    break;
                }
            }
            if (incoming && !hero::core::conversation_snapshot_validate(*incoming, ss, g,
                    use_mtp && (stages.empty() || mtp_first) ? &mtp.kv_state() : nullptr, err)) {
                std::fprintf(stderr, "hero serve: conversation cache: discard invalid snapshot (%s)\n", err.c_str());
                incoming.reset();
                err.clear();
            }

            if (incoming) {
                std::vector<int> restore_devs{-1};
                for (const auto& stp : stages) restore_devs.push_back(stp->dev);
                std::vector<uint64_t> restore_free;
                std::vector<uint8_t> restore_ready;
                int tight = -1;
                bool sampled = true;
                for (const int rd : restore_devs) {
                    const hero::core::OnDevice on(rd);
                    int cur = 0;
                    size_t fb = 0, tb = 0;
                    if (cudaGetDevice(&cur) != cudaSuccess || cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
                        (void) cudaGetLastError();
                        sampled = false;
                        break;
                    }
                    restore_free.push_back((uint64_t) fb);
                    restore_ready.push_back(hero::core::conversation_copy_stream_ready(cur) ? 1 : 0);
                }
                if (sampled &&
                    !hero::program::conv_cache::restore_fits(restore_free.data(), restore_ready.data(), restore_free.size(),
                                                               hero::program::conv_cache::kRestoreFirstUseMib << 20)) {
                    for (size_t k = 0; k < restore_free.size(); ++k)
                        if (!restore_ready[k] && restore_free[k] < (hero::program::conv_cache::kRestoreFirstUseMib << 20)) tight = (int) k;
                    std::fprintf(stderr, "hero serve: conversation cache: skip restore (%s has %lld MiB free and no copy stream "
                                         "yet, which needs up to %lld MiB); rereading the prompt\n",
                                 tight <= 0 ? "CUDA0" : ("stage " + std::to_string(tight)).c_str(),
                                 (long long) (tight >= 0 ? restore_free[(size_t) tight] >> 20 : 0),
                                 (long long) hero::program::conv_cache::kRestoreFirstUseMib);
                    auto retry = std::move(*incoming);
                    incoming.reset();
                    if (!conversations.put(std::move(retry)))
                        std::fprintf(stderr, "hero serve: conversation cache: could not return the skipped snapshot\n");
                    err.clear();
                }
            }
            if (borrow) {
                const hero::core::SavedConversation* donor = conversations.find(parked.serial);
                if (donor == nullptr ||
                    !hero::core::conversation_snapshot_validate(*donor, ss, g, use_mtp ? &mtp.kv_state() : nullptr,
                                                                  err)) {
                    std::fprintf(stderr, "hero serve: conversation cache: cannot borrow from a parked conversation "
                                         "(%s)\n", err.empty() ? "gone" : err.c_str());
                    borrow = false;
                    err.clear();
                }
            }

            bool pin_sibling = false;
            if (req_pin > 0 && req_ckpt && o.prompt_cache >= 3 && !from_live && !incoming && slot_source < 0 &&
                resume == req_pin && live_ok)
                for (const ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() == resume && c.pinned) pin_sibling = true;

            const size_t park_held = o.conversation_cache_park_gain > 0
                                         ? conversations.parked_prefix_tokens(live, live_imgs, checks, cvec_cached)
                                         : 0;
            const bool park_worth = o.conversation_cache_park_gain <= 0 || park_held == 0 ||
                                    (int64_t) live.size() >= (int64_t) park_held + o.conversation_cache_park_gain;

            struct ParkDrops {
                std::function<bool(const ConvCheckpoint&)>& f;
                ~ParkDrops() { f = nullptr; }
            } park_drops_reset{park_drops};
            if (park_async_env()) {
                const bool drops_all = incoming.has_value() || borrow || slot_source >= 0 || want_cvec != cvec_cached;
                park_drops = [&, drops_all](const ConvCheckpoint& c) {
                    return drops_all || (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                };
            }
            if (borrow && !pin_sibling && park_worth) {
                conversations.guard(parked.serial);
                const bool parked_ok = park_current(0);
                const bool blocked = conversations.guard_blocked();
                conversations.unguard();
                if (!parked_ok) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                if (blocked) {

                    std::fprintf(stderr, "hero serve: conversation cache: no room beside the parked conversation "
                                         "this request starts with; taking it instead of borrowing\n");
                    borrow = false;
                    if (const size_t at = conversations.index_of(parked.serial); at != SIZE_MAX)
                        incoming.emplace(conversations.take(at));
                    if (!park_current(incoming ? incoming->bytes() : 0)) {
                        std::printf("ERR %s\n", err.c_str());
                        return 1;
                    }
                }
            } else if ((!from_live || incoming || slot_source >= 0) && !pin_sibling && park_worth &&
                       !park_current(incoming ? incoming->bytes() : 0)) {
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            if (slot_source >= 0) {
                lent_slot = -1;
                const auto t0 = Clock::now();
                if (!copy_from_slot(slot_source, slot_ck, err)) {

                    std::fprintf(stderr, "hero batch: restoring slot %d failed (%s); reading the prompt\n",
                                 slot_source, err.c_str());
                    err.clear();
                    live.clear();
                    live_imgs.clear();
                    checks.clear();
                    resume = 0;
                    from_live = false;
                } else {
                    checks.clear();

                    if (slot_ck == nullptr && bs[(size_t) slot_source].partial && admit_slot == slot_source) {
                        resumed_from0 = bs[(size_t) slot_source].partial_from0;
                        resume_plan = bs[(size_t) slot_source].partial_plan;
                        resume_plan_at = slot_tokens;
                        resume_plan_end = resume_plan.to;
                        bs[(size_t) slot_source].partial = false;
                        bs[(size_t) slot_source].partial_plan = {};
                    }

                    const bool move_cks = slot_ckpt_move_env() && admit_slot == slot_source;
                    const int64_t ck_len = slot_ck != nullptr ? (int64_t) slot_ck->ids.size() : -1;
                    std::vector<ConvCheckpoint>& sc = bs[(size_t) slot_source].checks;

                    const std::vector<int32_t> copied_back = slot_ck != nullptr ? slot_ck->ids : bs[(size_t) slot_source].ids;
                    auto prefix_of_copied = [&](const ConvCheckpoint& c) {
                        return c.imgs.empty() && c.ids.size() <= copied_back.size() &&
                               std::equal(c.ids.begin(), c.ids.end(), copied_back.begin());
                    };

                    const ConvCheckpoint* first = slot_ck;
                    if (first != nullptr) {
                        if (move_cks) {
                            checks.push_back(std::move(sc[(size_t) (first - sc.data())]));
                            sc.erase(sc.begin() + (first - sc.data()));
                            first = nullptr;
                        } else {
                            checks.push_back(*first);
                        }
                    }

                    try {
                        for (auto it = sc.begin(); it != sc.end();) {
                            if ((int64_t) it->ids.size() > slot_tokens || &*it == first || !prefix_of_copied(*it)) {
                                ++it;
                            } else if (move_cks) {
                                checks.push_back(std::move(*it));
                                it = sc.erase(it);
                            } else {
                                checks.push_back(*it);
                                ++it;
                            }
                        }
                    } catch (const std::bad_alloc&) {
                        std::fprintf(stderr, "hero batch: slot %d: its shorter checkpoints were not all copied (out of "
                                             "memory); the rest are skipped\n", slot_source);
                    }
                    if (slot_ck != nullptr) {
                        for (ConvCheckpoint& c : checks)
                            if ((int64_t) c.ids.size() == ck_len) {
                                live = c.ids;
                                c.used = ++check_clock;
                                slot_ck = &c;
                            }
                        if (move_cks) moved_in = ck_len;
                    } else {
                        live = bs[(size_t) slot_source].ids;
                    }
                    live_imgs.clear();
                    resume = slot_tokens;
                    from_live = true;
                    std::fprintf(stderr, "hero batch: slot %d gave back %lld tokens of this conversation (%s) in "
                                 "%.1f ms\n", slot_source, (long long) slot_tokens,
                                 slot_ck != nullptr ? "its turn checkpoint" : "all it holds",
                                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
            }

            if (incoming && !kvg_ensure((int64_t) incoming->live.ids.size() + 256, kv_quiesce) &&
                (hero::core::conversation_park_vram_release_all() == 0 ||
                 !kvg_ensure((int64_t) incoming->live.ids.size() + 256, kv_quiesce))) {
                std::printf("ERR the K/V cannot grow to the parked conversation: no VRAM is left\n");
                return 1;
            }
            if (borrow) {
                const auto t0 = Clock::now();
                const hero::core::SavedConversation* donor = conversations.find(parked.serial);
                if (donor == nullptr ||
                    hero::core::conversation_snapshot_restore_prefix(*donor, parked.tokens, ss, g,
                                                                       use_mtp ? &mtp.kv_state() : nullptr, err) !=
                        hero::core::ConversationRestore::restored) {

                    std::printf("ERR restoring a borrowed conversation prefix: %s\n",
                                err.empty() ? "gone" : err.c_str());
                    return 1;
                }

                checks.clear();
                for (const ConvCheckpoint& c : donor->checkpoints)
                    if ((int64_t) c.ids.size() <= parked.tokens && starts_with(c.ids, c.imgs)) checks.push_back(c);
                for (const ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() == parked.tokens) { live = c.ids; live_imgs = c.imgs; }
                cvec_cached = donor->cvec;
                resume = parked.tokens;
                from_live = false;
                conversations.count_borrow();
                std::fprintf(stderr, "hero serve: conversation cache: borrowed %lld tokens from a parked "
                             "conversation, which stays parked, in %.1f ms; parked=%zu bytes=%zu borrowed=%zu\n",
                             (long long) resume, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                             conversations.size(), conversations.bytes(), conversations.borrowed());
            }
            if (incoming) {
                const auto t0 = Clock::now();
                if (hero::core::conversation_snapshot_restore(*incoming, ss, g,
                        use_mtp && (stages.empty() || mtp_first) ? &mtp.kv_state() : nullptr, err) !=
                    hero::core::ConversationRestore::restored) {

                    std::printf("ERR restoring parked conversation: %s\n", err.c_str());
                    return 1;
                }
                for (size_t i = 0; i < stages.size(); ++i) {
                    const hero::core::OnDevice on(stages[i]->dev);
                    if (hero::core::conversation_snapshot_restore(incoming->stage_images[i], stages[i]->ss, g,
                            use_mtp && !mtp_first && i + 1 == stages.size() ? &mtp.kv_state() : nullptr, err) !=
                        hero::core::ConversationRestore::restored) {
                        std::printf("ERR restoring parked conversation (stage CUDA%d): %s\n", stages[i]->dev,
                                    err.c_str());
                        return 1;
                    }
                    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("ERR stage sync\n"); return 1; }
                }
                if (use_mtp && std::getenv("HERO_SNAPSHOT_VERIFY") != nullptr) {
                    uint64_t draft_hash = 0;
                    const auto& draft_kv = stages.empty() || mtp_first ? incoming->kv.back() : incoming->stage_images.back().kv.back();
                    const hero::core::OnDevice on_d(stages.empty() || mtp_first ? 0 : stages.back()->dev);
                    if (!hero::core::conversation_kv_verify(draft_kv, mtp.kv_state(), g,
                            int64_t(incoming->live.ids.size()), false, draft_hash, err)) {
                        std::printf("ERR verifying restored draft KV: %s\n", err.c_str());
                        return 1;
                    }
                    std::fprintf(stderr, "hero serve: SNAPSHOT_VERIFY draft=%016llx cells=%lld mode=%d source=%s resident=%lld\n",
                                 (unsigned long long) draft_hash, (long long) draft_kv.cells,
                                 mtp.kv_state().kv_mode, "ram",
                                 (long long) (mtp.kv_state().n_slots * hero::kernels::qsa_real_shapes().page_size));
                }
                live = std::move(incoming->live.ids);
                live_imgs = std::move(incoming->live.imgs);
                if (stages.empty()) {
                    checks = std::move(incoming->checkpoints);
                } else {
                    hero::core::ConversationCheckpointSplit cs;
                    cs.stage0 = std::move(incoming->checkpoints);
                    for (auto& si : incoming->stage_images) cs.parts.push_back(std::move(si.checkpoints));
                    if (!hero::core::conversation_checkpoints_merge(std::move(cs), checks)) checks.clear();
                }
                cvec_cached = incoming->cvec;
                resume = parked.tokens;
                from_live = parked.live;
                if (std::getenv("HERO_SNAPSHOT_FULL_CAPTURE") == nullptr) {
                    std::vector<std::vector<hero::core::ConversationKv>> stage_kv;
                    for (auto& si : incoming->stage_images) stage_kv.push_back(std::move(si.kv));
                    conversations.retain(std::move(incoming->kv), int64_t(live.size()), std::move(stage_kv), live);
                }
                incoming.reset();
                lent_slot = -1;
                std::fprintf(stderr, "hero serve: conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu\n",
                             (long long) resume, from_live ? "live" : "checkpoint",
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                             conversations.size(), conversations.bytes());
            }
            if (want_cvec != cvec_cached) {
                live_ok = false;
                checks.clear();
                cvec_cached = want_cvec;
            }
            if (hero::kernels::cvec().loaded()) hero::kernels::cvec_set_enabled(want_cvec);

            auto off_path = [&](const ConvCheckpoint& c) {
                return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
            };
            if (ckpt_pool.on())
                ckpt_pool.erase_if(checks, off_path);
            else
                checks.erase(std::remove_if(checks.begin(), checks.end(), off_path), checks.end());
            live_ok = false;

            if (kvg.on) {
                kv_quiesce();

                static const bool hold_on = [] { const char* v = std::getenv("HERO_KV_GROW_HOLD"); return v != nullptr && std::atoi(v) != 0; }();
                if (!kvg_trim(n + 256, hold_on ? conversations.longest_tokens() + 256 : 0)) {
                    std::printf("ERR the K/V could not give its VRAM back to the expert cache\n");
                    std::fflush(stdout);
                    return 1;
                }
            }
            int64_t reread_to = -1;
            if (resume == 0) {
                hero::core::session_zero(ss, g, nullptr, main_cs);
                cudaStreamSynchronize(main_stream);
                for (auto& st : stages) {
                    const hero::core::OnDevice on(st->dev);
                    hero::core::session_zero(st->ss, g, nullptr, (void*) st->stream);
                    cudaStreamSynchronize(st->stream);
                }
                checks.clear();
            } else if (!from_live) {
                ConvCheckpoint* c = nullptr;
                for (ConvCheckpoint& k : checks) if ((int64_t) k.ids.size() == resume) c = &k;
                bool lent = false;
                if (c == nullptr && lent_slot >= 0)
                    for (ConvCheckpoint& k : bs[(size_t) lent_slot].checks)
                        if ((int64_t) k.ids.size() == resume && starts_with(k.ids, k.imgs)) { c = &k; lent = true; }
                if (!lent) lent_slot = -1;
                if (c != nullptr) c->used = ++check_clock;
                static const bool reread = std::getenv("HERO_CKPT_REREAD") != nullptr;
                if (reread && c != nullptr) {

                    hero::core::session_zero(ss, g, nullptr, main_cs);
                    cudaStreamSynchronize(main_stream);
                    for (auto& st : stages) {
                        const hero::core::OnDevice on(st->dev);
                        hero::core::session_zero(st->ss, g, nullptr, (void*) st->stream);
                        cudaStreamSynchronize(st->stream);
                    }
                    reread_to = resume;
                    std::fprintf(stderr, "hero serve: HERO_CKPT_REREAD: reading %lld tokens again instead of "
                                         "restoring\n", (long long) resume);
                } else if (c == nullptr || !checkpoint_restore(*c, ss, g) || c->stage_parts.size() != stages.size() ||
                           [&] {
                               for (size_t i = 0; i < stages.size(); ++i) {
                                   const hero::core::OnDevice on(stages[i]->dev);
                                   if (!checkpoint_restore(c->stage_parts[i], stages[i]->ss, g)) return true;
                               }
                               return false;
                           }()) {
                    std::printf("ERR restoring a conversation checkpoint failed\n");
                    return 1;
                }
                if (lent && lent_slot == admit_slot) {

                    std::vector<ConvCheckpoint>& sc = bs[(size_t) lent_slot].checks;
                    const auto it = sc.begin() + (c - sc.data());
                    checks.push_back(std::move(*it));
                    sc.erase(it);
                    moved_in = resume;
                    lent_slot = -1;
                }
                if (lent && trace)
                    std::fprintf(stderr, "hero trace: the checkpoint at %lld restored from slot %d's%s\n",
                                 (long long) resume, lent_slot >= 0 ? lent_slot : admit_slot,
                                 lent_slot >= 0 ? "" : " (moved back into the chain)");
            }

            if (resume_plan.chunk <= 0 && resume > 0 && !stages.empty())
                for (const ConvCheckpoint& k : checks)
                    if ((int64_t) k.ids.size() == resume && k.plan.chunk > 0) {
                        if (reread_to <= 0) {
                            resume_plan = k.plan;
                            resume_plan_at = resume;
                            resume_plan_end = k.plan.to;
                        } else if (k.plan.from == 0) {
                            resume_plan = k.plan;
                            resume_plan_at = 0;
                            resume_plan_end = resume;
                        } else {
                            std::fprintf(stderr, "hero serve: HERO_CKPT_REREAD: the checkpoint is inside a "
                                                 "segment that started at %lld, so a read from 0 has other chunks\n",
                                         (long long) k.plan.from);
                        }
                        break;
                    }

            if (use_mtp && resume > 0 && reread_to <= 0) mtp.kv_restore(resume);
            tr("request", n, geni ? 1 : 0);
            req_times = ReqTimes{};
            if (use_mtp) mtp.set_prompt_len(n);

            if (use_mtp && mtp.cell_floor_enabled())
                mtp.set_cell_floor(resume > 0 && reread_to <= 0 ? kva_floors.floor_for(ids.data(), resume) : 0);
            const int64_t read_from = reread_to > 0 ? 0 : resume;
            conversations.limit_reuse(read_from);
            pp_total = n;
            pp_from = read_from;
            pp_reached = read_from;
            pp_exact = true;
            pp_t0 = r0;
            pp_next_check = reread_to > 0 || !req_ckpt ? INT64_MAX : resume + o.prompt_cache_every;
            pp_tail_saved = reread_to > 0 || !req_ckpt;
            {
                std::lock_guard<std::mutex> lk(part_mu);
                part_at.clear();
                std::fill(part_next.begin(), part_next.end(), pp_next_check);
            }
            std::printf("RESUME %lld\n", (long long) resume);
            hero::core::progress_at("reading the prompt, from token", read_from);
            std::fflush(stdout);

            static const bool no_short = std::getenv("HERO_CKPT_REREAD") != nullptr;
            int64_t req_short_read = o.short_read;
            if (short_read_off_once) {
                short_read_off_once = false;
                req_short_read = 0;
                std::fprintf(stderr, "hero serve: after non-finite logits in a prompt window (#3465): this request reads its "
                                     "whole prompt through the batched path, none of it through the verify windows\n");
            }
            auto windows_ok = [&](int64_t a, int64_t b) -> bool {
                if (no_short || b - a > req_short_read) return false;
                if (sp.embd_rows != nullptr)
                    for (int64_t i = a; i < b; ++i)
                        if (sp.embd_rows[i] != nullptr) return false;
                return true;
            };

            int pl_pw = pipe ? o.pipeline_windows : 0;
            float pl_theta = [] {
                const char* v = pipe_dbg_env("HERO_PIPELINE_THETA");
                return v ? (float) std::atof(v) : 0.2f;
            }();
            int pl_force_miss = [] {
                const char* v = pipe_dbg_env("HERO_PIPELINE_FORCE_MISS");
                return v ? std::max(0, std::atoi(v)) : 0;
            }();
            if (static const char* sw = pipe_dbg_env("HERO_PIPELINE_SWITCH"); sw != nullptr && pipe) {
                if (std::FILE* f = std::fopen(sw, "r")) {
                    char buf[256] = {};
                    const size_t nr = std::fread(buf, 1, sizeof buf - 1, f);
                    std::fclose(f);
                    buf[nr] = 0;
                    if (const char* q = std::strstr(buf, "pw=")) pl_pw = std::max(0, std::min(2, std::atoi(q + 3)));
                    if (const char* q = std::strstr(buf, "theta=")) pl_theta = (float) std::atof(q + 6);
                    if (const char* q = std::strstr(buf, "force_miss=")) pl_force_miss = std::max(0, std::atoi(q + 11));
                    if (const char* q = std::strstr(buf, "short_read=")) req_short_read = std::max(0LL, std::atoll(q + 11));
                    std::fprintf(stderr, "hero pipeline switch: pw=%d theta=%.3f force_miss=%d short_read=%lld\n", pl_pw,
                                 pl_theta, pl_force_miss, (long long) req_short_read);
                }
            }

            auto read_windows_pl = [&](int64_t a, int64_t b, std::string& e) -> bool {
                hero::core::progress_at("reading the prompt (pipelined verify windows), from token", a);
                if (!pl_prepare(e)) return false;
                for (int par = 0; par < 2; ++par) PV[0][par]->set_head_sampling(false);
                struct Restore {
                    hero::core::Verifier* v[2];
                    ~Restore() { v[0]->set_head_sampling(true); v[1]->set_head_sampling(true); }
                } restore{{PV[0][0], PV[0][1]}};
                struct Win { int T; int64_t q; };
                std::vector<Win> wins;
                for (int64_t q = a; q < b;) {
                    const int T = (int) std::min<int64_t>(S, b - q);
                    wins.push_back({T, q});
                    q += T;
                }
                const size_t N = wins.size();
                std::vector<int32_t> w0((size_t) S), w1((size_t) S), nx((size_t) S);
                size_t l0 = 0, f0 = 0, l1 = 0, f1 = 0;
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                auto fail = [&](std::string why) -> bool {
                    pl_drain();
                    e = why.empty() ? std::string("a pipelined prompt window failed") : why;
                    return false;
                };
                while (f1 < N) {
                    if (stop_req.load()) return fail("cancelled");

                    while (l0 < N && l0 < f0 + 2 && l0 < f1 + 2) {
                        const Win& w = wins[l0];
                        for (int t = 0; t < w.T; ++t) w0[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
                        hero::core::Verifier& v = *PV[0][l0 & 1];
                        if (!v.pl_launch(w.T, w0.data(), w.q, e) || !v.pl_commit_async(w.T, e)) return fail(e);
                        ++l0;
                    }
                    if (f0 < l0) {
                        hero::core::Verifier& v = *PV[0][f0 & 1];
                        if (v.service(win_pool_fn, PSD[f0 & 1], e) < 0) return fail(e);
                        if (v.done(e)) {
                            if (!v.pl_finish(nullptr, e)) return fail(e);
                            ++f0;
                        } else if (!e.empty()) return fail(e);
                    }
                    if (l1 < f0 && l1 == f1) {
                        const Win& w = wins[l1];
                        for (int t = 0; t < w.T; ++t) w1[(size_t) t] = (int32_t) cur[(size_t) (w.q + t)];
                        hero::core::Verifier& v = *PV[1][l1 & 1];
                        if (pl_mtp_live[l1 & 1]) {
                            const hero::core::OnDevice on(mtp.device());
                            cudaStreamWaitEvent(v.stream(), pl_mtp_ev[l1 & 1], 0);
                        }
                        if (!v.pl_launch(w.T, w1.data(), w.q, e) || !v.pl_commit_async(w.T, e)) return fail(e);
                        ++l1;
                    }
                    if (f1 < l1) {
                        hero::core::Verifier& v = *PV[1][f1 & 1];
                        if (v.service(win_pool_fn, PSD[f1 & 1], e) < 0) return fail(e);
                        if (v.done(e)) {
                            if (!v.pl_finish(nullptr, e)) return fail(e);
                            if (nonfinite_hit(v, "prompt")) return fail("non-finite logits (#879)");
                            const Win& w = wins[f1];
                            for (int t = 0; t < w.T; ++t) nx[(size_t) t] = (int32_t) cur[(size_t) (w.q + t + 1)];
                            if (!mtp.prefill(v.final_R(0), nx.data(), w.T, w.q, e, false)) return fail(e);
                            {
                                const hero::core::OnDevice on(mtp.device());
                                cudaEventRecord(pl_mtp_ev[f1 & 1], mtp.stream());
                            }
                            pl_mtp_live[f1 & 1] = true;
                            pp_reached = w.q + w.T;
                            ++f1;
                        } else if (!e.empty()) return fail(e);
                    }
                    if (drive.d.failed) return fail(drive.d.fail ? drive.d.fail : "the expert pool failed");
                }
                pl_drain();
                pl_mtp_live[0] = pl_mtp_live[1] = false;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) pp_total, ms,
                            ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0);
                hero::core::progress_beat();
                std::fflush(stdout);
                return true;
            };

            auto read_windows = [&](int64_t a, int64_t b, std::string& e) -> bool {

                if (pipe && n_stages == 2 && pl_pw >= 1 && std::getenv("HERO_LOGPOS") == nullptr) return read_windows_pl(a, b, e);
                hero::core::progress_at("reading the prompt (verify windows), from token", a);

                struct NoHeadSampling {
                    hero::core::Verifier& v;
                    explicit NoHeadSampling(hero::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
                    ~NoHeadSampling() { v.set_head_sampling(true); }
                } no_head_sampling(ver);
                std::vector<int32_t> win((size_t) S), outw((size_t) S), nxt((size_t) S);
                pp_exact = true;
                for (int64_t q = a; q < b;) {
                    if (stop_req.load()) { e = "cancelled"; return false; }
                    pp_exact = false;
                    const int T = (int) std::min<int64_t>(S, b - q);
                    for (int t = 0; t < T; ++t) {
                        win[(size_t) t] = (int32_t) cur[(size_t) (q + t)];
                        nxt[(size_t) t] = (int32_t) cur[(size_t) (q + t + 1)];
                    }
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    if (!ver.run(T, win.data(), q, win_pool_fn, win_pool_user, outw.data(), e) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
                        return false;
                    }
                    if (nonfinite_hit(ver, "prompt")) {
                        e = "non-finite logits (#879)";
                        return false;
                    }

                    static std::FILE* logpos = [] {
                        const char* p = std::getenv("HERO_LOGPOS");
                        return p != nullptr ? std::fopen(p, "ab") : nullptr;
                    }();
                    static const int32_t logpos_extra = [] {
                        const char* p = std::getenv("HERO_LOGPOS_EXTRA");
                        return p != nullptr ? (int32_t) std::atoi(p) : (int32_t) 248046;
                    }();
                    if (logpos != nullptr && !ver.window_logprobs(nxt.data(), T, q, logpos_extra, logpos, e))
                        return false;
                    if (!ver.commit(T, e) || (use_mtp && !mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e))) return false;
                    q += T;
                    pp_reached = q;
                    pp_exact = true;
                }

                if (!ver.wait_commit(e)) return false;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) pp_total, ms,
                            ms > 0.0 ? 1000.0 * (double) (b - pp_from) / ms : 0.0);
                hero::core::progress_beat();
                std::fflush(stdout);
                return true;
            };

            static const bool refill_parts = [] { const char* v = std::getenv("HERO_REFILL_PARTS"); return v != nullptr && std::atoi(v) != 0; }();
            auto refill_issue = [&](PfPart& p, std::string& e) -> bool {
                tr("refill start", (long long) p.lent.size());
                const hero::core::OnDevice on(p.dev);
                for (const auto& [i, slot] : p.lent) {
                    hero::core::BlobPart parts[3];
                    const int np = refill_parts && !refill_blocking() ? srcp->blob_parts(i / g.n_expert, i % g.n_expert, parts) : 0;
                    if (np > 0) {
                        if (!p.cache->fill_slot_queued_parts(slot, parts, np, e)) return false;
                        host_res[(size_t) i] = slot;
                        continue;
                    }
                    const uint8_t* b = srcp->blob_stable(i / g.n_expert, i % g.n_expert);
                    const int64_t nb = (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
                    if (b == nullptr || !(refill_blocking() ? p.cache->fill_slot_blocking(slot, b, e, nb)
                                                            : p.cache->fill_slot_queued(slot, b, e, nb)))
                        return false;
                    if (!refill_blocking()) srcp->note_async_read(b, nullptr);
                    host_res[(size_t) i] = slot;
                }
                return true;
            };
            auto refill_wait = [&](PfPart& p, std::string& e) -> bool {
                const hero::core::OnDevice on(p.dev);
                if (!p.cache->sync_queued(e)) return false;
#if defined(_WIN32)

                for (const auto& [i, slot] : p.lent)
                    srcp->release(i / g.n_expert, i % g.n_expert);
#endif
                p.lent.clear();
                p.lent_chunk = 0;
                return true;
            };
            auto refill_one = [&](PfPart& p, std::string& e) -> bool {
                if (p.lent.empty()) return true;
                return refill_issue(p, e) && refill_wait(p, e);
            };

            static const bool refill_serial = std::getenv("HERO_REFILL_SERIAL") != nullptr;
            auto refill = [&](std::string& e) -> bool {
                const auto t_rf = Clock::now();
                int64_t n_lent = 0, n_parts = 0;
                for (PfPart& p : pf_parts)
                    if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
                if (n_parts > 1 && !refill_serial) {
                    for (PfPart& p : pf_parts)
                        if (!p.lent.empty() && !refill_issue(p, e)) return false;
                    for (PfPart& p : pf_parts)
                        if (!p.lent.empty() && !refill_wait(p, e)) return false;
                } else {
                    for (PfPart& p : pf_parts)
                        if (!p.lent.empty() && !refill_one(p, e)) return false;
                }
                if (n_parts > 0) res_upload();
                if (trace && n_parts > 0) {
                    std::fprintf(stderr, "hero trace: refilled %lld slots on %lld stage(s) in %.1f ms\n",
                                 (long long) n_lent, (long long) n_parts,
                                 std::chrono::duration<double, std::milli>(Clock::now() - t_rf).count());
                    std::fflush(stderr);
                }
                return true;
            };

            int64_t seg_lend = 0;
            auto lend = [&](int64_t tokens, std::string& e, int64_t exact) -> bool {
                seg_lend = 0;
                if (pf_parts.empty()) return true;
                const auto t_ln = Clock::now();

                const int64_t want_full = planned_chunk(tokens, o.prefill_chunk, pf_plan_chunk);

                const int64_t want_seg = o.prefill_head_alias ? o.prefill_chunk
                                       : split_small > 0 && tokens <= split_small_max ? std::min(want_full, split_small)
                                                                                     : want_full;

                const int64_t want = exact > 0 ? std::min(exact, o.prefill_chunk) : want_seg;
                if (want <= 0) {
                    e = "prefill: cannot lend buffers for an empty request segment";
                    return false;
                }
                bool any = false;
                for (PfPart& p : pf_parts) {
                    if (p.first < 0) continue;
                    if (!p.lent.empty()) {
                        if (want <= p.lent_chunk) continue;

                        if (!refill_one(p, e)) return false;
                    }
                    const hero::core::OnDevice on(p.dev);
                    int64_t want_p = want;
                    int32_t first = p.first_now;

                    if (!o.prefill_head_alias) {

                        int64_t need_p = part_slots(p, want_p);
                        while ((need_p <= 0 || need_p + 128 > p.cache->slots()) && want_p > 256) {
                            want_p = std::max<int64_t>(256, want_p / 2 / 256 * 256);
                            need_p = part_slots(p, want_p);
                        }
                        if (need_p <= 0 || need_p + 128 > p.cache->slots()) {
                            e = "prefill: no chunk of this request fits the slots that can be lent (#2090)";
                            return false;
                        }
                        if (want_p != want)
                            std::fprintf(stderr, "hero serve: prompt chunk %lld -> %lld tokens for this request: its "
                                         "buffers do not fit the slots that can be lent (#2090)\n", (long long) want,
                                         (long long) want_p);
                        if (need_p > p.cache->slots() - p.first)
                            std::fprintf(stderr, "hero serve: the loan for a chunk of %lld tokens (%lld slots) is larger than the "
                                         "auto chunk's (%lld slots): starting it earlier (#2090)\n", (long long) want_p,
                                         (long long) need_p, (long long) (p.cache->slots() - p.first));
                        first = (int32_t) (p.cache->slots() - need_p);
                    }
                    if (want_p != p.sp->chunk() || first != p.first_now) {
                        if (!p.sp->relayout(want_p, p.cache->device_slot(first), part_bytes(p, first), e)) return false;
                        p.first_now = first;
                    }
                    for (int64_t l = p.lb; l < p.le; ++l)
                        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                            const size_t i = (size_t) (l * g.n_expert + ex);
                            if (host_res[i] >= first) {
                                p.lent.emplace_back((int32_t) i, host_res[i]);
                                host_res[i] = hero::core::kNotResident;
                                any = true;
                            }
                        }
                    p.lent_chunk = want_p;
                }
                for (const PfPart& p : pf_parts)
                    if (p.first >= 0) seg_lend = std::max(seg_lend, p.lent_chunk);
                if (any) res_upload();
                if (trace) {
                    int64_t n_lent = 0;
                    for (const PfPart& p : pf_parts) n_lent += (int64_t) p.lent.size();
                    std::fprintf(stderr, "hero trace: lent %lld slots for %lld tokens in %.1f ms\n", (long long) n_lent,
                                 (long long) want, std::chrono::duration<double, std::milli>(Clock::now() - t_ln).count());
                    std::fflush(stderr);
                }
                return true;
            };

            static const double decode_share = [] {
                const char* v = std::getenv("HERO_BATCH_DECODE_SHARE");
                return v != nullptr ? std::max(0.0, std::atof(v)) : 0.5;
            }();
            bool batch_fatal = false;
            int64_t il_parts = 0;
            double il_ms = 0;
            int64_t yielded_at = -1;
            int yielded_slot = -1;

            int64_t req_chunk = 0, req_chunk_len = 0;
            auto read_part = [&](int64_t a0, int64_t b0, std::string& e) -> bool {

                ConvCheckpoint::PromptPlan plan;
                if (!stages.empty()) {
                    if (resume_plan.chunk > 0 && a0 == resume_plan_at) {
                        using hero::prefill::Prefill;
                        const ConvCheckpoint::PromptPlan& rp = resume_plan;
                        if (b0 == resume_plan_end && rp.from >= 0 && rp.from <= a0 && (a0 - rp.from) % rp.chunk == 0 &&
                            rp.chunk <= sp.chunk() && Prefill::pipe_key(rp.pipe) == Prefill::pipe_key(Prefill::pipe_setting())) {
                            plan = rp;
                        } else {
                            std::fprintf(stderr, "hero prefill: the read going on at %lld is not the segment "
                                                 "[%lld, %lld) it was planned in (%lld-token chunks): planned again\n",
                                         (long long) a0, (long long) rp.from, (long long) rp.to, (long long) rp.chunk);
                        }
                        resume_plan = {};
                    }
                    if (plan.chunk <= 0) {
                        const int64_t c = sp.plan_chunk(b0 - a0);
                        if (c > 0) {
                            plan.chunk = c;
                            plan.from = a0;
                            plan.to = b0;
                            plan.lend = seg_lend;
                            plan.pipe = hero::prefill::Prefill::pipe_setting();
                            plan.single = b0 - a0 <= c;
                            plan.chunked = c < std::min(b0 - a0, sp.chunk());
                            if (plan.chunked) hero::prefill::Prefill::log_plan(b0 - a0, c, sp.stage_count());
                        }
                    }
                }
                const bool planned = plan.chunk > 0;
                const bool plan_single = planned && plan.single;
                if (b0 - a0 > req_chunk_len) {
                    req_chunk_len = b0 - a0;
                    req_chunk = planned ? std::min(plan.chunk, b0 - a0) : std::min(sp.chunk(), b0 - a0);
                }
                seg_plan = plan;
                struct SegPlanScope {
                    ConvCheckpoint::PromptPlan& p;
                    ~SegPlanScope() { p = {}; }
                } seg_plan_scope{seg_plan};
                auto run = [&](int64_t q, int64_t r) -> bool {
                    if (planned) sp.force_chunk(plan.chunk, plan_single, plan.chunked);
                    const bool run_ok = sp.run(ids.data() + q, r - q, q, e);
                    if (run_ok && q == 0 && sp.kva_floor() > 0) {
                        kva_floors.note(ids.data(), sp.kva_floor());
                        if (use_mtp && mtp.cell_floor_enabled()) mtp.set_cell_floor(sp.kva_floor());
                    }
                    return run_ok;
                };

                static const int64_t yield_chunks = [] {
                    const char* v = std::getenv("HERO_BATCH_YIELD_CHUNKS");
                    return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 8;
                }();

                const int64_t C = planned ? std::max<int64_t>(1, sp.chunk() / plan.chunk) * plan.chunk
                                          : std::max<int64_t>(sp.chunk(), 1);
                const int64_t C_read = planned ? plan.chunk : C;

                auto give_way = [&](int ys, int64_t q, std::string& err) -> bool {
                    const bool can = ys < (int) bs.size() && !bs[(size_t) ys].active &&
                                     (admit_slot < 0 || ys == admit_slot) && req_imgs.empty() && o.prompt_cache > 0 &&
                                     b0 - q > std::max<int64_t>(C_read, o.short_read);
                    std::string ye;
                    const auto ty = Clock::now();
                    std::vector<int32_t> pre(ids.begin(), ids.begin() + q);
                    if (can) park_slot(ys);
                    if (can && copy_to_slot(ys, pre, ye)) {
                        BSlot& sl = bs[(size_t) ys];
                        sl = BSlot{};
                        sl.ids = std::move(pre);
                        sl.cached = true;
                        sl.partial = true;
                        sl.partial_from0 = read_from == 0 || resumed_from0;
                        if (planned) sl.partial_plan = plan;
                        sl.cvec = cvec_cached;
                        for (const ConvCheckpoint& c : checks)
                            if ((int64_t) c.ids.size() <= q && std::equal(c.ids.begin(), c.ids.end(), ids.begin(),
                                    [](int32_t x, int64_t y) { return (int64_t) x == y; }))
                                sl.checks.push_back(c);
                        yielded_at = q;
                        yielded_slot = ys;
                        std::fprintf(stderr, "hero batch: the prompt read gives way at %lld of %lld tokens; slot %d "
                                             "holds it (copied in %.1f ms)\n", (long long) q, (long long) n, ys,
                                     std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
                        err = "yield";
                        return true;
                    }
                    if (can) bs[(size_t) ys].cached = false;
                    std::fprintf(stderr, "hero batch: BYIELD %d not taken at %lld of %lld%s%s\n", ys, (long long) q,
                                 (long long) n, ye.empty() ? "" : ": ", ye.c_str());
                    return false;
                };

                static const bool pr_conc = [&] {
                    const char* v = std::getenv("HERO_PIPED_CONCURRENT");
                    if (v == nullptr || std::atoi(v) == 0) return false;
                    auto env_on = [](const char* k) {
                        const char* x = std::getenv(k);
                        return x != nullptr && std::atoi(x) != 0;
                    };
                    hero::program::ConcurrentReadSetup s;
                    s.prefill_help = env_on("HERO_PREFILL_HELP");
                    s.split_mtp_batch = env_on("HERO_SPLIT_MTP_BATCH");
                    s.fs_slots = env_on("HERO_FS_SLOTS");
                    s.pcie_dma = o.pcie_mode == "dma";

                    s.helper_caches = prefill_src != srcp;
                    for (int r = 0; r < 3; ++r) s.helper_caches |= o.expert_cache_remote[(size_t) r] > 0;
                    s.staged_source = srcp == &src && src.stages_blobs();
                    s.other_source = srcp != &src && srcp != &arena_src;
                    if (const char* why = hero::program::concurrent_read_off(s)) {
                        std::fprintf(stderr, "hero batch: HERO_PIPED_CONCURRENT is off beside %s\n", why);
                        return false;
                    }
                    return true;
                }();
                if (piped && pr_conc && req_imgs.empty()) {

                    if (use_mtp && !mtp.reserve_prefill(C, e)) return false;
                    if (!sp.reserve_uploads(C))
                        std::fprintf(stderr, "hero batch: the prompt path's pinned upload slots could not be "
                                             "reserved (they grow at first use)\n");

                    static const bool conc_unpin = [] {
                        const char* v = std::getenv("HERO_PIPED_CONCURRENT_UNPIN");
                        return v == nullptr || std::atoi(v) != 0;
                    }();
#if defined(_WIN32)
                    static const bool conc_on_host = std::getenv("HERO_TEST_CONC_ON_HOST_CPU") != nullptr;
                    std::vector<ULONG> host_cpu_sets;
                    if (conc_on_host) {
                        const HANDLE self = GetCurrentThread();
                        ULONG count = 0;
                        if (GetThreadSelectedCpuSets(self, nullptr, 0, &count) ||
                            GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
                            host_cpu_sets.resize(count);
                            if (count && !GetThreadSelectedCpuSets(self, host_cpu_sets.data(), count, &count))
                                host_cpu_sets.clear();
                        }
                        static bool said = false;
                        if (!said) {
                            said = true;
                            std::fprintf(stderr, "hero batch: test: the read's and the doorbell threads start on the "
                                                 "host thread's %zu CPU set(s)%s\n", host_cpu_sets.size(),
                                         conc_unpin ? ", then leave them (the fix)"
                                                    : " and stay there (as on Linux)");
                        }
                    }
#endif

                    if (conc_unpin && !hero::aux_cpus::enabled())
                        if (const int moved = hero::aux_cpus::release_host_inheritors(); moved > 0)
                            std::fprintf(stderr, "hero batch: %d threads that ran on the host thread's core moved off "
                                                 "it, for reads beside the slots\n", moved);
                    auto conc_thread_cpus = [&] {
                        hero::aux_cpus::pin_current_thread();
#if defined(_WIN32)
                        const HANDLE self = GetCurrentThread();
                        if (conc_on_host && !host_cpu_sets.empty())
                            SetThreadSelectedCpuSets(self, host_cpu_sets.data(), (ULONG) host_cpu_sets.size());
                        if (conc_unpin && conc_on_host) SetThreadSelectedCpuSets(self, nullptr, 0);
#else
                        if (conc_unpin && !hero::aux_cpus::enabled()) (void) hero::aux_cpus::place_off_host();
#endif
                    };

                    struct Doorbells {
                        std::atomic<bool> on{true};
                        std::thread th;
                        std::function<void()> wake, off;
                        ~Doorbells() {
                            on.store(false, std::memory_order_release);
                            if (wake) wake();
                            if (th.joinable()) th.join();
                            if (off) off();
                        }
                    } bells;
                    for (int k = 0; k < n_pipe; ++k) stage_verifier(k).set_external_serve(true);
                    conc_serving = true;
                    bells.off = [&] {
                        for (int k = 0; k < n_pipe; ++k) stage_verifier(k).set_external_serve(false);
                        conc_serving = false;
                    };
                    bells.wake = [&] {
                        std::lock_guard<std::mutex> lk(bell_mu);
                        bell_cv.notify_one();
                    };
                    bells.th = std::thread([&] {
                        conc_thread_cpus();
                        auto any_busy = [&] {
                            for (int k = 0; k < n_pipe; ++k)
                                if (stage_verifier(k).batch_busy()) return true;
                            return false;
                        };
                        while (bells.on.load(std::memory_order_acquire)) {
                            bool busy = false;
                            for (int k = 0; k < n_pipe; ++k) {
                                auto& vk = stage_verifier(k);
                                if (vk.batch_busy()) {
                                    busy = true;
                                    vk.batch_serve(win_pool_fn, win_pool_user);
                                }
                            }
                            if (busy) continue;

                            static const int test_sleep_us = [] {
                                const char* t = std::getenv("HERO_TEST_BELL_SLEEP_US");
                                return t != nullptr ? std::max(0, std::atoi(t)) : 0;
                            }();
                            if (test_sleep_us > 0) {
                                std::this_thread::sleep_for(std::chrono::microseconds(test_sleep_us));
                                continue;
                            }

                            std::unique_lock<std::mutex> lk(bell_mu);
                            bell_waiting.store(true, std::memory_order_relaxed);
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            bell_cv.wait_for(lk, std::chrono::milliseconds(2),
                                             [&] { return !bells.on.load(std::memory_order_acquire) || any_busy(); });
                            bell_waiting.store(false, std::memory_order_relaxed);
                        }
                    });
                    for (int64_t q0 = a0; q0 < b0;) {
                        const auto tc = Clock::now();
                        const int64_t rows0 = pipe_rows;

                        std::vector<std::pair<int64_t, double>> st0((size_t) n_pipe);
                        for (int k = 0; k < n_pipe; ++k)
                            st0[(size_t) k] = {stage_verifier(k).windows, stage_verifier(k).ms_host};
                        std::atomic<bool> done{false};
                        std::atomic<int> want_yield{-1};
                        bool read_ok = true;
                        std::string read_err;
                        in_prompt_read = true;
                        sp.stop_at_chunk = [&] { return want_yield.load(std::memory_order_acquire) >= 0; };
                        std::thread reader([&] {
                            conc_thread_cpus();
                            try {
                                if (planned) sp.force_chunk(plan.chunk, plan_single, plan.chunked);
                                read_ok = sp.run(ids.data() + q0, b0 - q0, q0, read_err);
                            } catch (const std::exception& x) {
                                read_ok = false;
                                read_err = std::string("the prompt read failed: ") + x.what();
                            } catch (...) {
                                read_ok = false;
                                read_err = "the prompt read failed";
                            }
                            done.store(true, std::memory_order_release);
                            { std::lock_guard<std::mutex> lk(in_mu); }
                            in_cv.notify_all();
                        });
                        struct ReadEnd {
                            std::thread& t;
                            std::function<bool()>& hook;
                            bool& reading;
                            ~ReadEnd() {
                                if (t.joinable()) t.join();
                                hook = nullptr;
                                reading = false;
                            }
                        } read_end{reader, sp.stop_at_chunk, in_prompt_read};
                        bool pump_ok = true;
                        size_t seen = 0;
                        while (!done.load(std::memory_order_acquire)) {
                            const bool decoding = pump_ok && (batch_on() || pipe_inflight());
                            if (decoding) pump_ok = pump(true);
                            std::unique_lock<std::mutex> lk(in_mu);
                            if (!decoding)
                                in_cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                                    return done.load(std::memory_order_acquire) || in_lines.size() != seen;
                                });

                            for (auto it = in_lines.begin(); it != in_lines.end();) {
                                if (it->rfind("BSTOP ", 0) == 0) {
                                    const int b = std::atoi(it->c_str() + 6);
                                    if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                                    it = in_lines.erase(it);
                                } else if (it->rfind("BYIELD ", 0) == 0 && want_yield.load() < 0) {
                                    want_yield.store(std::atoi(it->c_str() + 7), std::memory_order_release);
                                    it = in_lines.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                            seen = in_lines.size();
                        }
                        reader.join();
                        sp.stop_at_chunk = nullptr;
                        in_prompt_read = false;
                        if (!pump_ok || !pipe_drain()) {
                            batch_fatal = true;
                            e = "a pipelined batch window failed";
                            return false;
                        }
                        const int64_t q = read_ok && sp.stopped_at() >= 0 ? q0 + sp.stopped_at() : b0;
                        const double read_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc).count();
                        std::string per;
                        for (int k = 0; k < n_pipe; ++k) {
                            const auto& v = stage_verifier(k);
                            const int64_t w = v.windows - st0[(size_t) k].first;
                            char b[96];
                            const double host = w > 0 ? (v.ms_host - st0[(size_t) k].second) / (double) w : 0.0;
                            std::snprintf(b, sizeof b, "%sstage %d: %lld windows, %.1f ms host each", k ? "; " : "",
                                          k + 1, (long long) w, host);
                            per += b;
                        }
                        std::fprintf(stderr, "hero batch: read %lld tokens on a thread of its own in %.0f ms "
                                             "(concurrent, to %lld of %lld); the slots decoded %lld rows meanwhile "
                                             "(%.1f rows/s; %s)\n",
                                     (long long) (q - q0), read_ms, (long long) q, (long long) n,
                                     (long long) (pipe_rows - rows0),
                                     read_ms > 0.0 ? 1000.0 * (double) (pipe_rows - rows0) / read_ms : 0.0,
                                     per.c_str());
                        if (!read_ok) {
                            e = read_err;
                            return false;
                        }
                        if (q < b0 && give_way(want_yield.load(), q, e)) return false;
                        q0 = q;
                    }
                    return true;
                }

                static const int64_t pr_piece = [] {
                    const char* v = std::getenv("HERO_PIPED_READ_PIECE");
                    return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 0;
                }();
                static const double pr_cap = [] {
                    const char* v = std::getenv("HERO_PIPED_DECODE_MAX_MS");
                    return v != nullptr ? std::max(0.0, std::atof(v)) : 0.0;
                }();
                static const double pr_floor = [] {
                    const char* v = std::getenv("HERO_PIPED_DECODE_MIN_MS");
                    return v != nullptr ? std::max(0.0, std::atof(v)) : 0.0;
                }();
                const bool pr_on = piped && pr_piece > 0;
                auto piece_now = [&]() -> int64_t {
                    return pr_on ? hero::program::piped_read_piece(pr_piece, C)
                                 : hero::program::batch_read_piece(o.batch > 0, piped, !stages.empty(), batch_on(), C,
                                                                     yield_chunks);
                };

                auto piped_decode = [&](double budget_ms, std::string& err) -> bool {
                    const auto td = Clock::now();
                    in_prompt_read = true;
                    do {
                        if (!pump(true)) {
                            in_prompt_read = false; batch_fatal = true; err = "a pipelined batch window failed";
                            return false;
                        }
                    } while (batch_on() &&
                             std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget_ms);
                    if (!pipe_drain()) {
                        in_prompt_read = false; batch_fatal = true; err = "a pipelined batch window failed";
                        return false;
                    }
                    in_prompt_read = false;
                    ++il_parts;
                    il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
                    return true;
                };

                static Clock::time_point pr_prev_end{};
                static bool pr_have_prev = false;
                static double pr_prev_piece_ms = 0.0;
                if (pr_on) {
                    const double lead =
                        pr_prev_piece_ms > 0.0
                            ? hero::program::piped_decode_budget_ms(pr_prev_piece_ms, decode_share, pr_cap, pr_floor)
                            : (pr_cap > 0.0 ? pr_cap : std::max(pr_floor, 200.0));
                    const double since =
                        pr_have_prev ? std::chrono::duration<double, std::milli>(Clock::now() - pr_prev_end).count()
                                     : -1.0;
                    if (hero::program::piped_read_lead_in(true, batch_on(), since, lead)) {
                        const int64_t rows0 = pipe_rows;
                        const auto tl = Clock::now();
                        if (!piped_decode(lead, e)) return false;
                        std::fprintf(stderr, "hero batch: a read right after a read: the slots decoded %lld rows in "
                                             "%.0f ms first\n", (long long) (pipe_rows - rows0),
                                     std::chrono::duration<double, std::milli>(Clock::now() - tl).count());
                    }
                }
                int64_t piece = piece_now();
                if (piece <= 0) return run(a0, b0);
                for (int64_t q = a0; q < b0;) {
                    const int64_t r = std::min(b0, q + piece);
                    const auto tq = Clock::now();
                    if (!run(q, r)) return false;
                    const double piece_ms = std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
                    if (pr_on && r < b0) pr_prev_piece_ms = piece_ms;
                    const int64_t piece_tokens = r - q;
                    q = r;
                    if (q >= b0) continue;
                    int ys = -1;
                    {
                        std::lock_guard<std::mutex> lk(in_mu);
                        for (auto it = in_lines.begin(); it != in_lines.end();) {
                            if (it->rfind("BSTOP ", 0) == 0) {
                                const int b = std::atoi(it->c_str() + 6);
                                if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
                                it = in_lines.erase(it);
                            } else if (it->rfind("BYIELD ", 0) == 0) {
                                ys = std::atoi(it->c_str() + 7);
                                it = in_lines.erase(it);
                            } else {
                                ++it;
                            }
                        }
                    }
                    if (ys >= 0 && give_way(ys, q, e)) return false;

                    if (pr_on) {
                        if (!batch_on()) {
                            std::fprintf(stderr, "hero batch: piped read %lld tokens in %.0f ms (to %lld of %lld)\n",
                                         (long long) piece_tokens, piece_ms, (long long) q, (long long) n);
                            continue;
                        }
                        const double budget =
                            hero::program::piped_decode_budget_ms(piece_ms, decode_share, pr_cap, pr_floor);
                        const int64_t rows0 = pipe_rows;
                        const auto td = Clock::now();
                        if (!piped_decode(budget, e)) return false;
                        std::fprintf(stderr, "hero batch: piped read %lld tokens in %.0f ms (to %lld of %lld), "
                                             "then the slots decoded %lld rows in %.0f ms\n", (long long) piece_tokens,
                                     piece_ms, (long long) q, (long long) n, (long long) (pipe_rows - rows0),
                                     std::chrono::duration<double, std::milli>(Clock::now() - td).count());
                        continue;
                    }
                    if (decode_share <= 0.0 || !batch_on()) continue;
                    const double budget = decode_share * std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
                    const auto td = Clock::now();
                    in_prompt_read = true;
                    do {
                        if (!batch_step()) { in_prompt_read = false; batch_fatal = true; e = "a batch window failed"; return false; }
                    } while (batch_on() && std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget);
                    in_prompt_read = false;
                    ++il_parts;
                    il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
                    if (trace) {
                        std::fprintf(stderr, "hero trace: prompt chunk to %lld, then the slots decoded %.0f ms\n",
                                     (long long) q, std::chrono::duration<double, std::milli>(Clock::now() - td).count());
                        std::fflush(stderr);
                    }
                }
                if (pr_on) { pr_prev_end = Clock::now(); pr_have_prev = true; }
                return true;
            };
            apply_pending(true);
            const auto drain_t0 = Clock::now();
            const bool drained_ok = adapt_tick(true);

            serve_adapt_drain_ms = std::chrono::duration<double, std::milli>(Clock::now() - drain_t0).count();
            if (!drained_ok) {
                std::printf("ERR an adaptive refill failed\n");
                return 1;
            }

            hero::kernels::SamplerParams req_sp;
            req_sp.greedy = req_temperature <= 0.0f;
            req_sp.temperature = req_temperature;
            req_sp.top_p = req_top_p;
            req_sp.top_k = req_top_k;
            req_sp.seed = req_seed ? req_seed
                                   : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
            req_sp.min_p = std::clamp(req_min_p, 0.0f, 1.0f);
            req_sp.penalty_last_n = std::max(req_penalty_last_n, 0);
            req_sp.penalty_repeat = req_penalty_repeat;
            req_sp.penalty_freq = req_penalty_freq;
            req_sp.penalty_present = req_penalty_present;
            req_sp.counter = 0;
            if (!ver.set_logit_bias(req_bias, err) || (pipe && !ver_b.set_logit_bias(req_bias, err))) {
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            ver.set_sampling(req_sp);
            if (pipe) ver_b.set_sampling(req_sp);
            if (use_mtp) mtp.set_draft_sampling(req_sp);
            const bool gated_proposal = use_mtp && mtp.prob() && hero::core::spec_gate_pick() &&
                gated_proposal_usable(o.pipeline_windows < 2 && o.batch == 0 && n_stages == 1 && !multi_gpu && drive.d.remote_count == 0,
                                      o.lookup_chain, o.adapt_swaps, req_pcie_frac != 0.0 || o.pcie_frac_auto, spec_cost, S,
                                      req_spec_min_p);
            {

                static const bool aux_start = hero::aux_cpus::enabled();
                const bool was_on = hero::aux_cpus::enabled();
                const bool want = req_aux_cpus < 0 ? aux_start : req_aux_cpus != 0;
                hero::aux_cpus::set_enabled(want);
                if (want != was_on)
                    std::fprintf(stderr, "hero serve: aux cpus %s for this request%s\n", hero::aux_cpus::enabled() ? "ON" : "off",
                                 want && !hero::aux_cpus::enabled() ? " (asked for, but no CPU is spare: see the start-up line)" : "");
            }
            ver.pause_pcie_balance(req_pcie_set);
            drive.d.pcie_num = fulcrum::share_units(req_pcie_frac);

            for (int st = 0; st < split_drive.n; ++st)
                split_drive.pcie_num[st] = (st == 0 || split_same || req_pcie_frac != o.pcie_frac)
                                               ? drive.d.pcie_num : fulcrum::share_units(stages[(size_t) st - 1]->pcie_frac);
            if (pipe) for (int st = 0; st < split_drive.n; ++st) split_drive_b.pcie_num[st] = split_drive.pcie_num[st];
            const int hist_n = std::min(req_sp.penalty_last_n, kPenaltyWindowCap);
            ver.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            if (pipe) ver_b.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            bool cancelled = false;
            tr("prompt start", n - 1);

            int64_t turn_at = -1;
            if (o.prompt_cache > 0 && o.turn_token >= 0)
                for (int64_t i = n - 1; i > resume; --i)
                    if (ids[(size_t) i] == o.turn_token) { turn_at = i; break; }

            if (turn_at > 0 && o.tail_role_token >= 0)
                for (int64_t i = turn_at - 1; i > resume; --i)
                    if (ids[(size_t) i] == o.turn_token) {
                        if (ids[(size_t) i + 1] == o.tail_role_token) turn_at = i;
                        break;
                    }

            const int64_t last_turn = turn_at;
            if (!req_ckpt) turn_at = -1;
            int64_t root_at = -1;
            if (o.prompt_cache > 0 && o.turn_token >= 0 && o.prompt_cache_root > 0 && (read_from == 0 || resumed_from0))
                for (int64_t i = 1; i < last_turn; ++i)
                    if (ids[(size_t) i] == o.turn_token) {
                        if (i >= o.prompt_cache_root) root_at = i;
                        break;
                    }
            static const bool message_checkpoint = [] {
                const char* e = std::getenv("HERO_CACHE_MESSAGE_BOUNDARY");
                return e != nullptr && std::atoi(e) != 0;
            }();

            const int64_t message_at = message_checkpoint && !multi_gpu && o.prompt_cache > 0
                ? hero::program::message_checkpoint_boundary(ids, resume, turn_at, o.turn_token) : -1;

            int64_t pin_at = -1;
            auto pin_checkpoint = [&](int64_t L) {
                bool found = false;
                for (ConvCheckpoint& c : checks) {
                    c.pinned = (int64_t) c.ids.size() == L;
                    found = found || c.pinned;
                }
                return found;
            };
            if (req_pin > 0) {
                if (o.prompt_cache < 3 || !req_ckpt)
                    std::fprintf(stderr, "hero serve: pin=%lld ignored: %s\n", (long long) req_pin,
                                 req_ckpt ? "it needs --prompt-cache 3 or more" : "ckpt=0 keeps no checkpoint");
                else if (req_pin >= n - 1)
                    std::fprintf(stderr, "hero serve: pin=%lld ignored: the prefix must be shorter than the prompt "
                                 "(%lld tokens)\n", (long long) req_pin, (long long) n);
                else if (req_pin > read_from) pin_at = req_pin;
                else if (!pin_checkpoint(req_pin))
                    std::fprintf(stderr, "hero serve: pin=%lld: the cache has no checkpoint there to pin (it resumed from "
                                 "%lld)\n", (long long) req_pin, (long long) read_from);
            }
            std::vector<int64_t> cuts = {reread_to, root_at, message_at, turn_at, n - 1};
            if (pin_at >= 0) {
                cuts.push_back(pin_at);
                std::sort(cuts.begin(), cuts.end());
            }
            int64_t at = read_from;

            int64_t merge_at = -1;
            auto merge_from = [&](int64_t a0, int64_t to) -> int64_t {
                if (!admit_merge_first_env() || admit_slot < 0 || max_new != 1 || batch_mtp || pipe) return -1;
                if (to != n - 1 || to == turn_at || to == root_at || to == message_at || to == pin_at) return -1;
                if (!req_imgs.empty() || kvg.on || peer.valid() || remote_caches || remote_opt || fs_swap) return -1;
                if (std::getenv("HERO_LOGPOS") != nullptr) return -1;
                if (host_res.empty() || !pending.empty() ||
                    std::any_of(host_res.begin(), host_res.end(), [](int32_t r) { return r < 0; }))
                    return -1;
                int mt = hero::kernels::kVerifyMaxT;
                for (int k = 0; k < n_pipe; ++k) {
                    if (!stage_verifier(k).ar_live()) return -1;
                    mt = std::min(mt, stage_verifier(k).max_t());
                }
                if (mt < 2) return -1;
                return std::max(a0, n - mt);
            };
            for (const int64_t to : cuts) {
                if (to <= at) continue;
                err.clear();
                const bool win = windows_ok(at, to);
                if (win && !refill(err)) {
                    std::printf("ERR refilling a lent slot failed: %s\n", err.c_str());
                    return 1;
                }

                const int64_t plan_lend = resume_plan.chunk > 0 && at == resume_plan_at && to == resume_plan_end
                                              ? resume_plan.lend : 0;
                if (!win && !lend(to - at, err, plan_lend)) {
                    std::printf("ERR lending the prompt path its slots failed: %s\n", err.c_str());
                    return 1;
                }
                if (win) merge_at = merge_from(at, to);
                const int64_t read_to = merge_at >= 0 ? merge_at : to;
                const auto tsp = Clock::now();
                pp_exact = false;
                const bool sp_ok = read_to <= at || (win ? read_windows(at, read_to, err) : read_part(at, to, err));
                if (sp_ok) pp_exact = true;
                if (trace) {
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tsp).count();
                    (win ? req_times.windows_ms : req_times.read_ms) += ms;
                    std::fprintf(stderr, "hero trace: read %lld tokens (%s) in %.1f ms\n", (long long) (read_to - at),
                                 win ? "windows" : "batched", ms);
                    if (merge_at >= 0)
                        std::fprintf(stderr, "hero trace: the first window takes the last %lld prompt tokens\n",
                                     (long long) (n - merge_at));
                    std::fflush(stderr);
                }
                if (!sp_ok && nf_hit) {
                    cancelled = true;
                    break;
                }
                if (sp_ok && merge_at >= 0) {
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
                    std::printf("PP %lld %lld %.0f %.1f\n", (long long) to, (long long) pp_total, ms,
                                ms > 0.0 ? 1000.0 * (double) (to - pp_from) / ms : 0.0);
                    std::fflush(stdout);
                }
                if (!sp_ok) {
                    if (yielded_at < 0 && (batch_fatal || !stop_req.load())) {
                        std::fprintf(stderr, "hero serve: %s\n", err.c_str());
                        std::printf("ERR %s\n", err.c_str());

                        if (cudaPeekAtLastError() != cudaSuccess) {
                            std::fflush(stdout);
                            std::fflush(stderr);
                            std::_Exit(1);
                        }
                        return 1;
                    }
                    cancelled = true;
                    break;
                }
                at = to;
                if ((to == turn_at || to == root_at || to == message_at || to == pin_at) &&
                    !checkpoint_at(to, nullptr, to == message_at && to != turn_at && to != root_at && to != pin_at)) {
                    if (!ckpt_why.empty() || !checkpoint_failure_is_survivable()) {
                        std::printf("ERR saving a conversation checkpoint failed%s\n", ckpt_why.c_str());
                        return 1;
                    }
                    std::fprintf(stderr, "hero serve: checkpoint at %lld skipped: its state could not be copied out (see "
                                         "above); the request goes on without it\n", (long long) to);
                }
                if (to == pin_at && !pin_checkpoint(pin_at))
                    std::fprintf(stderr, "hero serve: pin=%lld: its checkpoint was not kept\n", (long long) pin_at);
                if (trace && to == message_at)
                    std::fprintf(stderr, "hero serve: message boundary checkpoint: %lld tokens, %lld tail\n",
                                 (long long) message_at, (long long) (turn_at - message_at));
            }
            if (!refill(err)) {
                std::printf("ERR refilling a lent slot failed: %s\n", err.c_str());
                return 1;
            }
            if (o.prefill_head_alias) {
                sp.reset();
                const auto head_t0 = Clock::now();
                if (!native_head.load(o.native_head_shards, g.n_embd, n_vocab, err)) {
                    std::printf("ERR restoring the native output head failed: %s\n", err.c_str());
                    return 1;
                }

                if (prefill_head_alias_at == nullptr) prefill_head_alias_at = native_head.weights();
                if (native_head.weights() != prefill_head_alias_at) {
                    std::printf("ERR --prefill-head-alias: the output head was reloaded at another address, so the "
                                "captured verify graphs would read freed memory\n");
                    return 1;
                }
                std::fprintf(stderr, "hero serve: --prefill-head-alias: output head restored in %.1f ms before decode\n",
                             std::chrono::duration<double, std::milli>(Clock::now() - head_t0).count());
            }
            tr("prompt done (slots refilled)");
            if (il_parts > 0)
                std::fprintf(stderr, "hero batch: the prompt was read in %lld parts, the slots decoding %.0f ms between "
                                     "them\n", (long long) il_parts + 1, il_ms);
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            std::printf("REUSED %lld\n", (long long) resume);
            std::fflush(stdout);

            const int merge_T = merge_at >= 0 && !cancelled ? (int) (n - merge_at) : 0;
            int64_t p = merge_T > 0 ? merge_at : n - 1;
            int32_t x = (int32_t) ids[(size_t) p];

            const size_t DS = (size_t) std::max(S, use_mtp ? mtp.max_t() : 0);
            const size_t WS = (size_t) std::max(S, merge_T);
            std::vector<int32_t> drafts(DS, 0), window(WS), outv(WS);
            std::vector<float> dprob(DS, 0.0f);
            std::array<float, 8> dwin_s{};
            std::vector<int32_t> sbuf((size_t) S, 0);
            const bool sfx_on = o.suffix_draft > 0 || o.lookup_chain > 0;
            if (sfx_on) {
                sfx.reset();
                for (int64_t t : ids) sfx.append((int32_t) t);
            }
            if (o.lookup_chain > 0) {
                extra_sources_reset();
                for (int64_t t : ids) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }
            }

            auto source_policy = policy;
            hero::core::MtpDrafter::DraftResult generation;
            hero::core::gated::Packet proposal;
            bool first_window = true;
            int64_t produced_n = 0, sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
            int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;
            int64_t t2_rej[8] = {}, t2_hit[8] = {};
            int64_t dp_tested[8] = {}, dp_ok[8] = {};
            std::vector<int32_t> cbuf((size_t) S, 0), ctail;
            hero::spec::PromptLookupSource lookup_src(sfx);
            static const bool chain_fixed = std::getenv("HERO_LOOKUP_CHAIN_FIXED") != nullptr;
            int64_t draft_offered = 0, draft_accepted = 0;

            std::vector<int32_t> consumed;
            consumed.reserve((size_t) (n + max_new + S));
            for (int64_t i = 0; i < p; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
            const char* finish = "length";
            const Clock::time_point d0 = Clock::now();

            static const bool dec_timing = std::getenv("HERO_DECODE_TIMING") != nullptr;
            struct DecSnap {
                double wait, pool, host, plan, actq, jobs, run;
                int64_t misses, entries, hits, pcie;
            };
            auto dec_snap = [&]() {
                return DecSnap{ver.ms_wait, ver.ms_pool, ver.ms_host, drive.d.ms_plan, drive.d.ms_actq, drive.d.ms_jobs,
                               drive.d.ms_run, drive.d.multi_misses, drive.d.multi_entries, drive.d.cache_hits,
                               drive.d.pcie_experts};
            };
            const DecSnap ds0 = dec_snap();
            double dt_run = 0, dt_commit = 0, dt_draft = 0;
            double dt_adapt_wait = 0, dt_adapt_join = 0;
            const int64_t dt_sw0 = ajob ? a_swapped : adapt_nswaps;
            int64_t dec_windows = 0, dec_T = 0;
            const int64_t decode_hits0 = drive.d.cache_hits;

            const int64_t ram0 = src.ram_reads(), files0 = src.file_reads();
            const uint64_t file_bytes0 = src.file_read_bytes();
            const int64_t decode_look0 = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;
            const int64_t offload0 = drive.d.offload_entries;
            pcie_auto.mark(drive.d.ms_run, drive.d.multi_misses);
            if (cancelled) finish = nf_hit ? "nonfinite" : "cancel";

            bool pl_ran = false;
            const bool pl_want = pipe && pl_pw >= 2 && pl_snap_ok;
            const char* pl_serial = !pl_want ? nullptr
                                  : hist_n > 0 ? "repetition penalties (penalty_last_n)"
                                  : mtp.coupled() ? "coupled draft sampling" : nullptr;
            if (pl_serial != nullptr) {
                static std::set<std::string> said;
                if (said.insert(pl_serial).second)
                    std::fprintf(stderr, "hero serve: --pipeline-windows: a request with %s decodes serially\n",
                                 pl_serial);
            }
            if (pl_want && pl_serial == nullptr && !cancelled && produced_n < max_new) {
                pl_ran = true;
                if (!pl_prepare(err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                struct PW {
                    int T = 0, seq = 0;
                    int64_t p = 0;
                    int32_t tok[8] = {};
                    float prob[8] = {};
                    float p_on = 0.0f;

                    bool ready = false, launched = false, finished = false, s1 = false, s1_done = false;
                    int fr = 0;
                    bool fl = false;
                    uint32_t com = 0;
                    bool spec = false;
                    bool made = false;
                    bool sfx = false;
                    int sfx_match = 0;
                };

                auto VF = [&](int st, const PW& w) -> hero::core::Verifier& { return stage_ver_p(st, w.seq & 1); };
                auto V1 = [&](const PW& w) -> hero::core::Verifier& { return *PV[1][w.seq & 1]; };
                auto SDf = [&](const PW& w) { return (void*) PSD[w.seq & 1]; };
                const float theta = pl_theta;
                const int force_miss = pl_force_miss;
                static const bool pl_log = pipe_dbg_env("HERO_PIPELINE_LOG") != nullptr;

                auto snap_take = [&](int st, int seq) -> bool {
                    if (!pl_snap_overlap) return true;
                    PlSnap& sn = pl_snaps[(size_t) st];
                    const hero::core::OnDevice on(sn.dev);
                    cudaStream_t cs = pl_stream[(size_t) st];
                    const int q = seq & 1;
                    return cudaEventRecord(sn.pre[q], cs) == cudaSuccess &&
                           cudaStreamWaitEvent(sn.side, sn.pre[q], 0) == cudaSuccess &&
                           cudaMemcpyAsync(sn.buf[q], sn.state, sn.bytes, cudaMemcpyDeviceToDevice, sn.side) == cudaSuccess &&
                           cudaEventRecord(sn.ev[q], sn.side) == cudaSuccess &&
                           (cudaStreamQuery(sn.side), true);
                };
                PW A, B, D;
                bool doomed = false;
                PW undo_w;
                int undo_keep = 0;
                int32_t undo_ple[2] = {-1, -1};
                int chain_kind = 0;
                bool early_used = false;
                bool b_done = false;
                int chain_n = 0;
                int64_t pl_spec = 0, pl_on = 0, pl_undo = 0, pl_gate = 0, pl_fm = 0;
                std::vector<int32_t> outp(8, 0);
                bool ending = false;
                A.T = 1;
                A.p = p;
                A.tok[0] = x;
                A.ready = true;
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;

                std::thread pl_adapt_thr;
                std::atomic<bool> pl_adapt_done{true};
                bool pl_adapt_ok = true;

                auto die = [&](const std::string& m) -> int {
                    std::fprintf(stderr, "hero serve: pipelined decode: %s\n", m.c_str());
                    hero::core::diag_pipeline_fn().store(nullptr);
                    hero::core::release_gpu_waits(stderr);
                    if (pl_adapt_thr.joinable()) pl_adapt_thr.join();
                    if (ajob) {
                        ajob->wait();
                        a_pl_idle = nullptr;
                    }
                    std::printf("ERR %s\n", m.c_str());
                    std::fflush(stdout);
                    return 1;
                };

                static const char* pl_trace_path = pipe_dbg_env("HERO_PIPELINE_TRACE");
                std::string pl_trace;
                const Clock::time_point pl_tr0 = Clock::now();
                auto tre = [&](const char* ev, int seq, int x0 = 0, int x1 = 0) {
                    if (pl_trace_path == nullptr) return;
                    char b[96];
                    std::snprintf(b, sizeof b, "%.3f %s %d %d %d\n",
                                  std::chrono::duration<double, std::milli>(Clock::now() - pl_tr0).count(), ev, seq, x0, x1);
                    pl_trace += b;
                };
                auto pump0 = [&](PW& w) -> bool {
                    if (!w.fl) return true;
                    hero::core::Verifier& v = VF(w.fr, w);

                    static const bool doom_skip = [] { const char* e = pipe_dbg_env("HERO_PIPELINE_DOOM_SKIP"); return e == nullptr || std::atoi(e) != 0; }();
                    const bool skip = doom_skip && doomed && &w == &D;
                    if (v.service(skip ? nullptr : &drive_pool_split, SDf(w), err) < 0) return false;
                    if (v.done(err)) {
                        if (!v.pl_finish(nullptr, err)) return false;
                        w.fl = false;
                        if (++w.fr == pl_nf) w.finished = true;
                        tre("F0", w.seq, w.fr, w.spec);
                    }
                    return err.empty();
                };

                auto t_rule = [&](const float* pr, int from, int avail) {
                    int T = S_mtp;
                    if (req_spec_min_p > 0.0) {
                        T = 1;
                        while (T < S_mtp && from + T - 1 < avail && pr[from + T - 1] >= (float) req_spec_min_p) ++T;
                    }
                    return std::max(1, std::min(T, 1 + avail - from));
                };

                auto make_b = [&](const int32_t* oc, const float* op, int base, int avail, float pa) {
                    B = PW{};
                    if (base >= avail) return;
                    B.seq = A.seq + 1;
                    B.p = A.p + A.T;
                    B.tok[0] = oc[base];
                    B.T = t_rule(op, base + 1, avail);
                    for (int i = 1; i < B.T; ++i) {
                        B.tok[i] = oc[base + i];
                        B.prob[i - 1] = op[base + i];
                    }
                    B.p_on = pa * op[base];
                    if (force_miss > 0 && ++pl_fm % force_miss == 0) B.tok[0] = B.tok[0] == 0 ? 1 : 0;
                    B.ready = true;
                    B.made = true;
                };

                std::vector<cudaEvent_t> fence_ev((size_t) n_stages, nullptr), exch_ev((size_t) n_stages, nullptr);
                for (int st = 0; st < n_stages; ++st) {
                    const hero::core::OnDevice on(stage_ver_p(st, 0).device());
                    cudaEventCreateWithFlags(&fence_ev[(size_t) st], cudaEventDisableTiming);
                    cudaEventCreateWithFlags(&exch_ev[(size_t) st], cudaEventDisableTiming);
                }
                auto stage_record = [&](std::vector<cudaEvent_t>& ev) {
                    for (int st = 0; st < n_stages; ++st) {
                        const hero::core::OnDevice on(stage_ver_p(st, 0).device());
                        cudaEventRecord(ev[(size_t) st], pl_stream[(size_t) st]);
                        (void) cudaStreamQuery(pl_stream[(size_t) st]);
                    }
                };
                auto stage_passed = [&](std::vector<cudaEvent_t>& ev) {
                    for (cudaEvent_t e : ev)
                        if (cudaEventQuery(e) == cudaErrorNotReady) return false;
                    return true;
                };

                adapt_fence = [&]() {
                    stage_record(fence_ev);
                    while (!stage_passed(fence_ev)) std::this_thread::yield();
                };
                src.prepare_overrides();

                bool exch_wait = false;
                std::vector<int32_t> pl_landed;
                auto pl_release = [&]() {
                    unpin_blobs(pin_live);
                    src.commit_exchanges();
                    for (const int32_t i : pl_landed) srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
                    pl_landed.clear();
                    exch_wait = false;
                };
                auto pl_apply = [&]() {
                    if (exch_wait) {
                        if (stage_passed(exch_ev)) pl_release();
                        return;
                    }
                    if (pending.empty() || cudaEventQuery(adapt_ev) != cudaSuccess) return;
                    for (auto& st : stages)
                        if (st->adapt_live && cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
                    for (auto& st : stages) st->adapt_live = false;
                    for (const auto& [i, slot] : pending) {
                        host_res[(size_t) i] = slot;
                        pl_landed.push_back(i);
                    }
                    pending.clear();
                    pending_age = 0;
                    res_upload();
                    stage_record(exch_ev);
                    exch_wait = true;
                };

                if (ajob) a_pl_idle = [&](int st) { return !PV[st][0]->in_flight() && !PV[st][1]->in_flight(); };
                double a_poll_ms = 0.0;
                auto pl_adapt = [&]() -> bool {
                    if (pl_adapt_thr.joinable() && pl_adapt_done.load()) {
                        pl_adapt_thr.join();
                        if (!pl_adapt_ok) return false;
                    }
                    if (pl_adapt_thr.joinable()) return true;
                    pl_apply();
                    if (!drive.d.usage.empty() && o.adapt_every > 0 && (rounds % o.adapt_iv(rounds)) == 0 && pending.empty() &&
                        !exch_wait) {
                        pl_adapt_done = false;
                        pl_adapt_thr = std::thread([&] { hero::platform::name_this_thread("hero-adapt"); hero::aux_cpus::pin_current_thread(); pl_adapt_ok = adapt(); pl_adapt_done = true; });
                    }
                    return true;
                };

                std::vector<int32_t> pl_sbuf((size_t) (2 * S), 0);

                static const float pl_lookup_pon = [] {
                    const char* v = pipe_dbg_env("HERO_PIPELINE_LOOKUP_PON");
                    return v ? (float) std::atof(v) : 0.75f;
                }();
                auto pick_lookup = [&](PW& w, const int32_t* chain0) {
                    if (o.suffix_draft <= 0 || w.seq == 0) return;
                    const int k = sfx.propose(2 * S - 1, pl_sbuf.data());
                    const int match = sfx.last_match();
                    if (k <= 0 || pl_sbuf[0] != chain0[0]) return;
                    const hero::spec::DraftPolicy::Pick pk = policy.choose(w.T, std::min(k, S - 1), match);
                    if (!pk.lookup) return;
                    w.T = pk.t;
                    for (int i = 1; i < w.T; ++i) {
                        w.tok[i] = pl_sbuf[(size_t) i - 1];
                        w.prob[i - 1] = 1.0f;
                    }
                    w.sfx = true;
                    w.sfx_match = match;
                    const int rest = k - (w.T - 1);
                    if (&w == &A && rest >= 1 && pl_lookup_pon > 0.0f && !b_done) {
                        B = PW{};
                        B.seq = A.seq + 1;
                        B.p = A.p + A.T;
                        B.T = std::min(S, rest);
                        for (int i = 0; i < B.T; ++i) B.tok[i] = pl_sbuf[(size_t) (A.T - 1 + i)];
                        for (int i = 1; i < B.T; ++i) B.prob[i - 1] = 1.0f;
                        B.p_on = pl_lookup_pon;
                        B.ready = true;
                        B.made = true;
                        b_done = true;
                        tre("CD", A.seq + 1, 3, (int) (1000.0f * B.p_on));
                    }
                };
                const Clock::time_point pl_t0 = Clock::now();
                for (int st = 0; st < 2; ++st)
                    for (int par = 0; par < 2; ++par) g_pl_diag.v[st][par] = PV[st][par];
                hero::core::diag_pipeline_fn().store(&pl_diag_print);
                auto pw_bits = [](const PW& w) {
                    return (w.ready ? 1 : 0) | (w.launched ? 2 : 0) | (w.finished ? 4 : 0) | (w.com != 0 ? 8 : 0) |
                           (w.s1 ? 16 : 0) | (w.s1_done ? 32 : 0);
                };

                double cls_ms[2] = {0, 0}, cls_tok[2] = {0, 0}, cls_n[2] = {0, 0};
                int64_t cal_n[10] = {}, cal_on[10] = {};
                double last_verdict = 0.0;
                int64_t pl_disagree = 0, pl_late = 0;
                static const bool pl_prestage = [] {
                    const char* v = pipe_dbg_env("HERO_PIPELINE_PRESTAGE");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                static const bool pl_agree = [] {
                    const char* v = pipe_dbg_env("HERO_PIPELINE_AGREE");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                auto ms_now = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - pl_t0).count(); };
                while (true) {
                    g_pl_diag.iters.fetch_add(1, std::memory_order_relaxed);
                    g_pl_diag.a_seq.store(A.seq, std::memory_order_relaxed);
                    g_pl_diag.a_bits.store(pw_bits(A), std::memory_order_relaxed);
                    g_pl_diag.b_bits.store(pw_bits(B), std::memory_order_relaxed);
                    g_pl_diag.d_bits.store(pw_bits(D), std::memory_order_relaxed);
                    g_pl_diag.chain_kind.store(chain_kind, std::memory_order_relaxed);
                    g_pl_diag.chain_live.store(mtp.chain_live() ? 1 : 0, std::memory_order_relaxed);
                    g_pl_diag.doomed.store(doomed ? 1 : 0, std::memory_order_relaxed);
                    g_pl_diag.ending.store(ending ? 1 : 0, std::memory_order_relaxed);

                    if (ajob && astate != AState::Idle) {
                        const double t = ms_now();
                        if (t - a_poll_ms >= 0.5) {
                            a_poll_ms = t;
                            if (!adapt_tick(false, false)) return die("an adaptive refill failed");
                        }
                    }

                    if ((doomed && !pump0(D)) || !pump0(A) || !pump0(B)) return die(err);
                    if (A.s1 && !A.s1_done) {
                        hero::core::Verifier& v = V1(A);
                        if (v.service(&drive_pool_split, SDf(A), err) < 0) return die(err);
                        if (v.done(err)) {
                            if (!v.pl_finish(outp.data(), err)) return die(err);
                            A.s1_done = true;
                            tre("F1", A.seq, A.T);
                        } else if (!err.empty()) return die(err);
                    }
                    if (drive.d.failed) return die(drive.d.fail ? drive.d.fail : "the expert pool failed");

                    if (doomed && !D.fl) {
                        for (int st = 0; st < pl_nf; ++st) {
                            if ((undo_w.com & (1u << st)) == 0) continue;
                            PlSnap& sn = pl_snaps[(size_t) st];
                            {
                                const hero::core::OnDevice on(sn.dev);
                                if (cudaMemcpyAsync(sn.state, sn.buf[pl_snap_overlap ? (undo_w.seq & 1) : 0], sn.bytes,
                                                    cudaMemcpyDeviceToDevice, pl_stream[(size_t) st]) != cudaSuccess)
                                    return die("restoring the GDN snapshot failed");
                            }
                            if (st == 0) {
                                ss.ple_prev[0] = undo_ple[0];
                                ss.ple_prev[1] = undo_ple[1];
                            }
                            if (!VF(st, undo_w).pl_commit_async(undo_keep, err)) return die(err);
                        }
                        doomed = false;
                        ++pl_undo;
                        tre("U", undo_w.seq, undo_keep);
                    }
                    if (ending) {
                        if (!doomed) break;
                        continue;
                    }

                    if (chain_kind != 0) {
                        const int k_ready = mtp.chain_outputs_ready(err);
                        if (k_ready < 0) return die(err);
                        if (chain_kind == 2 && !early_used) {

                            const int k = k_ready;
                            bool decided = k >= S_mtp - 1;
                            if (!decided && req_spec_min_p > 0.0)
                                for (int j = 0; j < k; ++j)
                                    if (mtp.chain_prob()[j] < (float) req_spec_min_p) { decided = true; break; }
                            if (decided) {
                                A.T = t_rule(mtp.chain_prob(), 0, std::min(k, S_mtp - 1));
                                for (int i = 1; i < A.T; ++i) {
                                    A.tok[i] = mtp.chain_tok()[i - 1];
                                    A.prob[i - 1] = mtp.chain_prob()[i - 1];
                                }
                                pick_lookup(A, mtp.chain_tok());
                                A.ready = true;
                                early_used = true;
                                tre("CE", A.seq, A.T);
                            }
                        }
                        const int r = mtp.chain_poll(err);
                        if (r < 0) return die(err);
                        const int k = r == 1 ? chain_n : k_ready;
                        const int32_t* oc = mtp.chain_tok();
                        const float* op = mtp.chain_prob();
                        if (r == 1 && chain_kind == 2 && !early_used) {
                            A.T = t_rule(op, 0, std::min(chain_n, S_mtp - 1));
                            for (int i = 1; i < A.T; ++i) {
                                A.tok[i] = oc[i - 1];
                                A.prob[i - 1] = op[i - 1];
                            }
                            pick_lookup(A, oc);
                            A.ready = true;
                            early_used = true;
                        }
                        if (!b_done && (chain_kind == 1 || early_used)) {
                            const int base = A.T - 1;
                            bool decided = r == 1 || k >= base + S_mtp;
                            if (!decided && k > base + 1 && req_spec_min_p > 0.0)
                                for (int j = base + 1; j < k; ++j)
                                    if (op[j] < (float) req_spec_min_p) { decided = true; break; }
                            if (decided) {
                                float pa = 1.0f;
                                if (chain_kind == 1) {

                                    bool agree = true;
                                    for (int i = 0; i + 1 < A.T; ++i) {
                                        if (oc[i] != A.tok[i + 1]) agree = false;
                                        pa *= pl_agree ? op[i] : A.prob[i];
                                    }
                                    if (pl_agree && !agree) { pa = 0.0f; ++pl_disagree; }
                                } else {
                                    for (int i = 0; i + 1 < A.T; ++i) pa *= A.prob[i];
                                }
                                if (!A.sfx) make_b(oc, op, base, k, pa);

                                if (B.ready && B.p_on >= theta && pl_prestage && !VF(0, B).in_flight() && !doomed) {
                                    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                                    for (int i = 0; i < A.T; ++i) { prev[0] = prev[1]; prev[1] = A.tok[i]; }
                                    if (!VF(0, B).prestage(B.T, B.tok, B.p, prev, err)) return die(err);
                                }
                                b_done = true;
                                tre("CD", A.seq, chain_kind, (int) (1000.0f * B.p_on));
                                if (pl_log)
                                    std::fprintf(stderr, "hero pipeline: chain %d for p=%lld T=%d: B T=%d p_on %.3f (%d "
                                                         "outputs)\n", chain_kind, (long long) A.p, A.T, B.T, B.p_on, k);
                            }
                        }
                        if (r == 1) chain_kind = 0;
                    }

                    if (A.ready && !A.fl && A.fr < pl_nf && !doomed) {
                        const int st = A.fr;
                        if (st == 0 && A.p + A.T > o.max_context) { ending = true; continue; }
                        if (ajob && st == 0) a_gap(0);
                        if (!snap_take(st, A.seq)) return die("the GDN snapshot failed");
                        if (!VF(st, A).pl_launch(A.T, A.tok, A.p, err)) return die(err);
                        A.fl = true;
                        if (st == 0) A.launched = true;
                        tre("L0", A.seq, A.T, st);
                    }

                    static const int pl_spec_depth = [] {
                        const char* v = pipe_dbg_env("HERO_PIPELINE_SPEC_DEPTH");
                        return v ? std::max(1, std::atoi(v)) : 1 << 20;
                    }();
                    if (B.ready && !B.fl && B.fr < pl_nf && B.fr < pl_spec_depth && A.fr > B.fr && !doomed) {
                        const int st = B.fr;
                        if (st > 0 || (B.p_on >= theta && B.p + B.T <= o.max_context)) {
                            if (ajob && st == 0) a_gap(0);
                            PlSnap& sn = pl_snaps[(size_t) st];
                            cudaStream_t cs = pl_stream[(size_t) st];
                            {
                                const hero::core::OnDevice on(sn.dev);
                                if (pl_snap_overlap ? cudaStreamWaitEvent(cs, sn.ev[A.seq & 1], 0) != cudaSuccess
                                                    : cudaMemcpyAsync(sn.buf[0], sn.state, sn.bytes,
                                                                      cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
                                    return die("the GDN snapshot failed");
                            }
                            if (st == 0) {
                                undo_ple[0] = ss.ple_prev[0];
                                undo_ple[1] = ss.ple_prev[1];
                            }
                            if (!VF(st, A).pl_commit_async(A.T, err) || !snap_take(st, B.seq) ||
                                !VF(st, B).pl_launch(B.T, B.tok, B.p, err))
                                return die(err.empty() ? std::string("the GDN snapshot failed") : err);
                            A.com |= 1u << st;
                            B.fl = true;
                            if (st == 0) {
                                B.launched = true;
                                B.spec = true;
                                ++pl_spec;
                            }
                            tre("L0", B.seq, B.T, 10 + st);
                        } else {
                            B.ready = false;
                            ++pl_gate;
                        }
                    }

                    if (A.finished && !A.s1) {
                        if (chain_kind == 1 && !B.ready) ++pl_late;
                        if (ajob) a_gap(1);
                        if (!V1(A).pl_launch(A.T, A.tok, A.p, err)) return die(err);
                        A.s1 = true;
                        tre("L1", A.seq, A.T);
                    }

                    if (!A.s1_done) continue;

                    while (chain_kind != 0 && mtp.chain_live())
                        if (mtp.chain_poll(err) < 0) return die(err);
                    if (chain_kind != 0 && !B.launched && !B.made) B = PW{};
                    chain_kind = 0;
                    const int a = fulcrum::accepted_drafts({A.tok, size_t(A.T)}, outp);
                    if (!V1(A).pl_commit_async(a + 1, err)) return die(err);
                    for (int i = 0; i <= a; ++i) consumed.push_back(A.tok[i]);
                    draft_offered += A.T - 1;
                    draft_accepted += a;
                    ++rounds;
                    if (drive.d.fs) drive.d.fs->completed.fetch_add(1, std::memory_order_release);
                    ++dec_windows;
                    dec_T += A.T;
                    const bool nf = nonfinite_hit(V1(A), "decode");
                    const auto outputs = fulcrum::select_output({outp.data(), size_t(a + 1)},
                                                                nf ? 0 : max_new - produced_n, o.eos_ids);
                    const bool eos = outputs.stopped;
                    for (int i = 0; i < outputs.count; ++i) {
                        std::printf("T %d\n", (int) outp[(size_t) i]);
                        if (req_logprobs >= 0) emit_lp_line(V1(A), i, outp[(size_t) i], req_logprobs, req_allowed);
                        hero::core::progress_beat();
                        ++produced_n;
                        if (o.suffix_draft > 0) sfx.append(outp[(size_t) i]);
                    }
                    std::fflush(stdout);
                    if (nf) finish = "nonfinite";
                    else if (eos) finish = "stop";
                    else if (stop_req.load()) finish = "cancel";
                    const bool last = nf || eos || produced_n >= max_new || stop_req.load();
                    const bool on = !nf && B.launched && a == A.T - 1 && B.tok[0] == outp[(size_t) A.T - 1];
                    if (B.made) {
                        const bool would = a == A.T - 1 && B.tok[0] == outp[(size_t) A.T - 1];
                        const int bin = std::min(9, std::max(0, (int) (B.p_on * 10.0f)));
                        cal_n[bin] += 1;
                        cal_on[bin] += would ? 1 : 0;
                    }
                    tre("V", A.seq, a, on ? 1 : (B.launched ? -1 : 0));
                    {
                        const double now = ms_now();
                        const int c = A.spec ? 1 : 0;
                        if (A.sfx) { ++sfx_windows; sfx_drafts += A.T - 1; sfx_ok += a; }
                        if (A.seq > 0 && !last) policy.observe(A.sfx, A.T, a, A.sfx_match, now - last_verdict);
                        cls_ms[c] += now - last_verdict;
                        cls_tok[c] += a + 1;
                        cls_n[c] += 1;
                        last_verdict = now;
                    }
                    if (pl_log)
                        std::fprintf(stderr, "hero pipeline: verdict p=%lld T=%d a=%d B %s%s (B front %d%s, A com %x) out",
                                     (long long) A.p, A.T, a, B.launched ? "launched" : B.ready ? "ready" : "none",
                                     on ? " ON" : "", B.fr, B.fl ? "+" : "", A.com);
                    if (pl_log) {
                        for (int i = 0; i <= a; ++i) std::fprintf(stderr, " %d", (int) outp[(size_t) i]);
                        std::fprintf(stderr, "\n");
                    }
                    x = outp[(size_t) a];
                    p = A.p + a + 1;
                    pcie_auto_step(req_pcie_frac);
                    if (!last && !ajob && !pl_adapt()) return die("an adaptive refill failed");
                    if (on && !last) {
                        ++pl_on;

                        mtp.set_source_R(V1(A).final_R(0));
                        chain_n = std::min(hero::kernels::kVerifyMaxT - 1, B.T + S_mtp - 1);
                        if (!mtp.chain_launch(A.T, outp.data(), A.p, a, B.tok + 1, B.T - 1, chain_n, chain_n, err))
                            return die(err);
                        chain_kind = 1;
                        tre("CL", A.seq, 1);
                        early_used = false;
                        b_done = false;

                        for (int st = 0; st < pl_nf; ++st)
                            if ((A.com & (1u << st)) == 0 && !VF(st, A).pl_commit_async(A.T, err)) return die(err);
                        A = B;
                        B = PW{};
                    } else {

                        for (int st = 0; st < pl_nf; ++st)
                            if ((A.com & (1u << st)) == 0 && !VF(st, A).pl_commit_async(a + 1, err)) return die(err);
                        if (B.launched) {
                            doomed = true;
                            D = B;
                            undo_w = A;
                            undo_keep = a + 1;
                        }

                        B = PW{};
                        if (!last) {
                            mtp.set_source_R(V1(A).final_R(0));
                            chain_n = hero::kernels::kVerifyMaxT - 1;
                            if (!mtp.chain_launch(A.T, outp.data(), A.p, a, nullptr, 0, chain_n, chain_n, err))
                                return die(err);
                            chain_kind = 2;
                            tre("CL", A.seq, 2);
                            early_used = false;
                            b_done = false;
                            PW nA;
                            nA.seq = A.seq + 1;
                            nA.p = A.p + a + 1;
                            nA.tok[0] = outp[(size_t) a];
                            A = nA;
                        }
                    }

                    if (!last && ajob && !adapt_tick(false)) return die("an adaptive refill failed");
                    if (last) ending = true;
                }
                pl_drain();
                hero::core::diag_pipeline_fn().store(nullptr);
                if (pl_adapt_thr.joinable()) pl_adapt_thr.join();
                adapt_fence = nullptr;
                if (exch_wait) pl_release();

                a_pl_settle();
                for (cudaEvent_t ev : fence_ev) if (ev) cudaEventDestroy(ev);
                for (cudaEvent_t ev : exch_ev) if (ev) cudaEventDestroy(ev);
                if (pl_trace_path != nullptr && !pl_trace.empty()) {
                    if (std::FILE* f = std::fopen(pl_trace_path, "a")) {
                        std::fprintf(f, "# request p0=%lld\n", (long long) (n - 1));
                        std::fwrite(pl_trace.data(), 1, pl_trace.size(), f);
                        std::fclose(f);
                    }
                }

                for (int st = 0; st < n_stages; ++st) stage_ver_p(st, 0).absorb_stats(stage_ver_p(st, 1));
                if (!pl_adapt_ok) {
                    std::printf("ERR an adaptive refill failed\n");
                    return 1;
                }
                while (mtp.chain_live() && mtp.chain_poll(err) == 0) {}
                mtp.set_source_R(ver.final_R_all());
                const double pl_ms = std::chrono::duration<double, std::milli>(Clock::now() - pl_t0).count();
                dt_run += pl_ms;
                if (dec_timing) {
                    auto avg = [](double s_, double n_) { return n_ > 0 ? s_ / n_ : 0.0; };
                    std::fprintf(stderr, "hero pipeline: %lld windows in %.0f ms (%.2f ms/window): %lld speculative, %lld on "
                                         "the path, %lld rolled back, %lld below the gate (theta %.2f)\n",
                                 (long long) dec_windows, pl_ms, avg(pl_ms, (double) dec_windows), (long long) pl_spec,
                                 (long long) pl_on, (long long) pl_undo, (long long) pl_gate, theta);
                    std::fprintf(stderr, "hero pipeline classes: fresh %.0f windows %.2f ms %.2f tok | speculative %.0f "
                                         "windows %.2f ms %.2f tok | forced-chain disagreements %lld, chain late %lld\n",
                                 cls_n[0], avg(cls_ms[0], cls_n[0]), avg(cls_tok[0], cls_n[0]), cls_n[1],
                                 avg(cls_ms[1], cls_n[1]), avg(cls_tok[1], cls_n[1]), (long long) pl_disagree,
                                 (long long) pl_late);
                    std::fprintf(stderr, "hero pipeline: drafter on CUDA%d: %.3f ms of host time per chain launch (%.3f ms of it "
                                         "staging the source rows, %lld times so far)\n", mtp.device(),
                                 avg(mtp.ms_draft, (double) mtp.rounds), avg(mtp.ms_src, (double) mtp.n_src), (long long) mtp.n_src);
                    std::string cal;
                    char b[48];
                    for (int i = 0; i < 10; ++i)
                        if (cal_n[i] > 0) {
                            std::snprintf(b, sizeof b, " %.1f:%lld/%lld", i / 10.0, (long long) cal_on[i], (long long) cal_n[i]);
                            cal += b;
                        }
                    std::fprintf(stderr, "hero pipeline calibration (p_on decile: on/scored):%s\n", cal.c_str());
                }
            }
            while (!pl_ran && !cancelled && produced_n < max_new) {
                int T = 1;
                policy.set_context(p);
                const bool merged = first_window && merge_T > 0;
                bool from_sfx = false;
                int sfx_match = 0;
                if (gated_proposal) {
                    const int room = (int) std::min<int64_t>(S, o.max_context - p);
                    source_policy.apply_costs(p);
                    if (!prepare_gated_window(proposal, generation, sfx, source_policy, o.suffix_draft > 0,
                                               first_window, room, S_mtp, (int) ver.vocab(), (float) req_spec_min_p,
                                               mtp.spec_q(), drafts.data(), dprob.data(), sbuf.data(), sfx_match, err)) {
                        std::printf("ERR %s\n", err.c_str()); return 1;
                    }
                    T = proposal.T; from_sfx = proposal.from_sfx;
                    if (first_window && merge_T > 0) T = merge_T;
                } else {
                    T = use_mtp ? S_mtp : 1;
                    if (use_mtp && spec_cost && !first_window) {
                        T = std::clamp(chain_rows, 1, S_mtp);
                    } else if (use_mtp && req_spec_min_p > 0.0) {
                        T = 1;
                        while (T < S_mtp && dprob[(size_t) T - 1] >= (float) req_spec_min_p) ++T;
                    }
                    if (first_window) T = merge_T > 0 ? merge_T : 1;

                    if (o.suffix_draft > 0 && !first_window) {
                        const int k = sfx.propose(S - 1, sbuf.data());
                        sfx_match = sfx.last_match();

                        const bool probabilistic = use_mtp && mtp.prob();
                        if (k > 0 && (probabilistic || !use_mtp || sbuf[0] == drafts[0])) {
                            const hero::spec::DraftPolicy::Pick pk = probabilistic
                                ? source_policy.choose(S_mtp, k, sfx_match) : policy.choose(T, k, sfx_match);
                            if (pk.lookup) { T = pk.t; from_sfx = true; }
                        }
                    }
                }
                std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) std::min<size_t>(dprob.size(), 8), dwin_s.begin());

                int chain_n = 0, cm = 0;
                if (o.lookup_chain > 0 && !first_window && !from_sfx && T < S) {
                    int csrc = -1;
                    const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);
                    chain_n = hero::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                                 std::min(o.lookup_chain, S - T), o.lookup_chain_min,
                                                                 cbuf.data(), &cm, &csrc);

                    if (chain_n > 0 && !chain_fixed) {
                        double p_mtp = 1.0;
                        for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                        chain_n = policy.chain(T, p_mtp, chain_n, cm);
                    }
                }
                const int T_mtp = T;
                T += chain_n;
                const bool timed_round = !first_window;
                const Clock::time_point round0 = Clock::now();
                if (p + T > o.max_context) break;
                window[0] = x;
                for (int i = 1; i < T_mtp; ++i)
                    window[(size_t) i] = merged     ? (int32_t) ids[(size_t) (p + i)]
                                         : from_sfx ? sbuf[(size_t) i - 1]
                                                    : drafts[(size_t) i - 1];
                for (int i = 0; i < chain_n; ++i) window[(size_t) (T_mtp + i)] = cbuf[(size_t) i];
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;

                const Clock::time_point taw0 = Clock::now();
                const bool asw_skip = first_window || merged;
                double asw_wait_ms = 0;
                if (adapt_nowait()) apply_pending(false);
                else if (aov && !pending.empty() && !aflipped) {

                    if (src.complement_ready() && !src.soft_commit_exchanges()) {
                        apply_pending(true);
                    } else {
                        for (const auto& [i, slot] : pending) host_res[(size_t) i] = slot;
                        res_upload();
                        aflipped = true;
                        ++aov_flips;
                        agate.active.store(true, std::memory_order_release);
                    }
                }
                else if (pending.empty() || ++pending_age >= adapt_lag()) apply_pending(true);

                static const int ram_adapt_n = [] {
                    const char* e = std::getenv("HERO_RAM_ADAPT");
                    return e != nullptr ? std::max(0, std::atoi(e)) : 0;
                }();
                if (ram_adapt_n > 0 && ram_adapt2.on && !first_window && !drive.d.usage.empty() && pending.empty() &&
                    (!ajob || astate == AState::Idle) && src.complement_ready() && !multi_gpu && !peer.valid() &&
                    !remote_opt && o.batch == 0) {

                    ram_adapt2.installed += src.ram_install(host_res.data(), g.n_expert);
                    for (float& x : ram_adapt2.seed) x *= 0.95f;
                    struct Cand { float score; int32_t e; };
                    struct RamSwap2 { float gain; int32_t layer, in, out; };
                    std::vector<RamSwap2> swaps;
                    std::vector<Cand> ins, outs;
                    for (int64_t l = 0; l < g.n_layers; ++l) {
                        const float* u = drive.d.usage.data() + l * g.n_expert;
                        const float* sd = ram_adapt2.seed.empty() ? nullptr : ram_adapt2.seed.data() + l * g.n_expert;
                        const int32_t* r = host_res.data() + l * g.n_expert;
                        ins.clear();
                        outs.clear();
                        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                            if (r[e] >= 0) continue;
                            const float ue = u[e] + (sd != nullptr ? sd[e] : 0.0f);
                            if (src.has_resident(l, e)) outs.push_back({ue, e});
                            else if (ue >= 2.0f) ins.push_back({ue, e});
                        }

                        if (ram_adapt2.skip_top > 0 && !ins.empty()) {
                            std::vector<float> du;
                            for (const Cand& c : ins) du.push_back(u[c.e]);
                            const size_t k = std::min(du.size(), (size_t) ram_adapt2.skip_top);
                            std::nth_element(du.begin(), du.begin() + (std::ptrdiff_t) (k - 1), du.end(), std::greater<float>());
                            const float top = du[k - 1];
                            size_t dropped = 0;
                            ins.erase(std::remove_if(ins.begin(), ins.end(), [&](const Cand& c) {
                                          if (dropped < k && u[c.e] >= top) { ++dropped; return true; }
                                          return false;
                                      }), ins.end());
                        }
                        if (ins.empty() || outs.empty()) continue;
                        const size_t P = (size_t) ram_adapt2.per_layer;
                        const size_t ni = std::min(ins.size(), 2 * P), no = std::min(outs.size(), P);
                        std::partial_sort(ins.begin(), ins.begin() + (std::ptrdiff_t) ni, ins.end(),
                                          [](const Cand& a, const Cand& b) { return a.score > b.score; });
                        std::partial_sort(outs.begin(), outs.begin() + (std::ptrdiff_t) no, outs.end(),
                                          [](const Cand& a, const Cand& b) { return a.score < b.score; });
                        ins.resize(ni);
                        for (Cand& c : ins) {
                            if (src.ram_queued(l, c.e)) { c.score = -1.0f; continue; }
                            c.score *= src.tier_of(l, c.e) == 1 ? ram_adapt2.cached_w : 1.0f;
                        }
                        std::sort(ins.begin(), ins.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
                        const double bytes = (double) std::max<uint64_t>(1, src.blob_bytes(l));
                        size_t oi = 0;
                        for (size_t k = 0; k < ins.size() && oi < no; ++k) {
                            while (oi < no && src.ram_queued(l, outs[oi].e)) ++oi;
                            if (oi >= no) break;
                            const float gain = ins[k].score - outs[oi].score;
                            if (ins[k].score <= 0.0f || gain < 1.0f) break;
                            swaps.push_back({(float) (gain / bytes * 1048576.0), (int32_t) l, ins[k].e, outs[oi].e});
                            ++oi;
                        }
                    }
                    std::sort(swaps.begin(), swaps.end(), [](const RamSwap2& a, const RamSwap2& b) { return a.gain > b.gain; });
                    int staged_n = 0;
                    for (const RamSwap2& x : swaps) {
                        if (staged_n >= ram_adapt_n) break;
                        if (src.ram_stage(x.layer, x.in, x.out)) ++staged_n;
                    }
                } else
                if (ram_adapt_n > 0 && !first_window && !drive.d.usage.empty() && pending.empty() &&
                    (!ajob || astate == AState::Idle) && src.complement_ready() && !multi_gpu && !peer.valid() &&
                    !remote_opt && o.batch == 0) {

                    constexpr float kRamAdaptRouted = 2.0f, kRamAdaptUnused = 0.5f;
                    constexpr size_t kRamAdaptPerLayer = 4;
                    struct RamSwap { float gain; int32_t layer, in, out; };
                    std::vector<RamSwap> swaps;
                    std::vector<int32_t> ins, outs;
                    for (int64_t l = 0; l < g.n_layers; ++l) {
                        const float* u = drive.d.usage.data() + l * g.n_expert;
                        const int32_t* r = host_res.data() + l * g.n_expert;
                        ins.clear();
                        outs.clear();
                        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                            if (r[e] >= 0) continue;
                            if (src.has_resident(l, e)) outs.push_back(e);
                            else if (u[e] >= kRamAdaptRouted) ins.push_back(e);
                        }
                        const size_t ni = std::min(ins.size(), kRamAdaptPerLayer), no = std::min(outs.size(), kRamAdaptPerLayer);
                        std::partial_sort(ins.begin(), ins.begin() + (std::ptrdiff_t) ni, ins.end(),
                                          [&](int32_t a, int32_t b) { return u[a] > u[b]; });
                        std::partial_sort(outs.begin(), outs.begin() + (std::ptrdiff_t) no, outs.end(),
                                          [&](int32_t a, int32_t b) { return u[a] < u[b]; });
                        for (size_t i = 0; i < ni && i < no && u[outs[i]] < kRamAdaptUnused; ++i)
                            swaps.push_back({u[ins[i]] - u[outs[i]], (int32_t) l, ins[i], outs[i]});
                    }
                    std::sort(swaps.begin(), swaps.end(),
                              [](const RamSwap& a, const RamSwap& b) { return a.gain > b.gain; });

                    int file_left = ram_adapt_n;
                    for (const RamSwap& x : swaps) {
                        if (src.replace_resident_staged(x.layer, x.in, x.out)) continue;
                        if (file_left > 0) { --file_left; src.replace_resident(x.layer, x.in, x.out); }
                    }
                }
                if (!adapt_tick(false)) {
                    std::printf("ERR an adaptive refill failed\n");
                    return 1;
                }
                asw_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - taw0).count();
                dt_adapt_wait += asw_wait_ms;
                if (hist_n > 0) {

                    hero::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T,
                                                  hist_n, hist_stage.data());
                    const hero::core::OnDevice on_h(hist_dev);
                    cudaMemcpy(d_hist, hist_stage.data(), (size_t) T * (size_t) hist_n * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
                }

                if (kvg.on && p + T + 64 > kvg.cells &&
                    !kvg_ensure(p + T + 64, adapt_quiesce)) {
                    std::printf("ERR the K/V cannot grow: no VRAM is left\n");
                    return 1;
                }
                tr("window", p, T);
                const Clock::time_point tw0 = Clock::now();

                if (gated_proposal) ver.set_spec_proposal(proposal.n_q ? proposal.mu.data() : nullptr, proposal.n_q);
                else if (use_mtp && mtp.prob() && !from_sfx && !first_window && T_mtp > 1) ver.set_spec_q(mtp.spec_q(), T_mtp - 1);
                const auto decode_pool_fn = use_mtp && mtp.prob() ? invariant_win_pool_fn : win_pool_fn;
                if (!ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {
                    std::printf("ERR %s\n", drive.d.failed && drive.d.fail ? drive.d.fail : err.c_str());
                    return 1;
                }
                if (aflipped) apply_pending(true);

                if (first_window) {
                    static const char* fl = std::getenv("HERO_DUMP_FIRST_LOGITS");
                    static int fl_n = 0;
                    if (fl != nullptr) {
                        std::vector<float> row((size_t) ver.vocab());
                        const std::string path = std::string(fl) + "." + std::to_string(fl_n++);
                        std::FILE* f = ver.copy_logits(merged ? T - 1 : 0, row.data()) ? std::fopen(path.c_str(), "wb") : nullptr;
                        if (f == nullptr || std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size())
                            std::fprintf(stderr, "hero serve: HERO_DUMP_FIRST_LOGITS: cannot write %s\n", path.c_str());
                        if (f) std::fclose(f);
                    }
                }
                const int a = merged ? T - 1 : fulcrum::accepted_drafts({window.data(), size_t(T)}, outv);
                if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
                if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }
                if (!from_sfx && !first_window)
                    for (int d = 0; d < T_mtp - 1 && d < 8 && d <= a; ++d) { ++dp_tested[d]; dp_ok[d] += d < a; }
                if (hero::core::MtpDrafter::top2_env() && !from_sfx && !first_window && a < T_mtp - 1 && a < 8) {
                    ++t2_rej[a];
                    if (mtp.top2(a) == outv[(size_t) a]) ++t2_hit[a];
                }
                const Clock::time_point tw1 = Clock::now();
                std::thread adapt_thr;
                bool adapt_ok = true;

                if (!drive.d.usage.empty() && !ajob && ((rounds + 1) % o.adapt_iv(rounds)) == 0)
                    adapt_thr = std::thread([&] { hero::platform::name_this_thread("hero-adapt"); hero::aux_cpus::pin_current_thread(); adapt_ok = adapt(); });
                if (!ver.commit(a + 1, err)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                if (nonfinite_hit(ver, first_window ? "first decode" : "decode")) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    if (!adapt_ok) {
                        std::printf("ERR an adaptive refill failed\n");
                        return 1;
                    }
                    finish = "nonfinite";
                    break;
                }

                if (merged && use_mtp && !mtp.prefill(ver.final_R_all(), window.data() + 1, T - 1, p, err)) {
                    if (adapt_thr.joinable()) adapt_thr.join();
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }

                for (int i = 0; i <= a; ++i) consumed.push_back(window[(size_t) i]);
                if (!merged) {
                    draft_offered += T - 1;
                    draft_accepted += a;
                }
                const bool initial_round = first_window;
                first_window = false;
                const int first_output = merged ? a : 0;
                const auto outputs = fulcrum::select_output({outv.data() + first_output, size_t(a + 1 - first_output)},
                                                            max_new - produced_n, o.eos_ids);
                const bool eos = outputs.stopped;
                for (int i = first_output; i < first_output + outputs.count; ++i) {
                    std::printf("T %d\n", (int) outv[(size_t) i]);
                    if (req_logprobs >= 0) emit_lp_line(ver, i, outv[(size_t) i], req_logprobs, req_allowed);
                    hero::core::progress_beat();
                    ++produced_n;
                    if (sfx_on) sfx.append(outv[(size_t) i]);
                    if (o.lookup_chain > 0) extra_sources_append(&outv[(size_t) i], 1);
                }
                std::fflush(stdout);
                ++rounds;
                if (drive.d.fs) drive.d.fs->completed.fetch_add(1, std::memory_order_release);
                const Clock::time_point tw2 = Clock::now();

                if (use_mtp && hist_n > 0 && mtp.coupled() && !eos && produced_n < max_new)
                    mtp.set_draft_history(consumed.data(), (int64_t) consumed.size(), outv[(size_t) a]);
                generation = {};
                const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p + a + 1, o.max_context);
                const bool drafted = !use_mtp || eos || produced_n >= max_new ||
                                     mtp.draft(T, outv.data(), p, a, drafts.data(), err, dprob.data(), (float) req_spec_min_p,
                                               nullptr, gated_proposal ? &generation : nullptr);
                {
                    const Clock::time_point tw3 = Clock::now();
                    auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
                    dt_run += msd(tw0, tw1); dt_commit += msd(tw1, tw2); dt_draft += msd(tw2, tw3);
                    ++dec_windows; dec_T += merged ? 1 : T;
                }
                pcie_auto_step(req_pcie_frac);
                if (adapt_thr.joinable()) {
                    const Clock::time_point taj0 = Clock::now();
                    adapt_thr.join();
                    const double asw_join = std::chrono::duration<double, std::milli>(Clock::now() - taj0).count();
                    dt_adapt_join += asw_join;
                    asw_wait_ms += asw_join;
                }
                if (!adapt_ok) {
                    std::printf("ERR an adaptive refill failed\n");
                    return 1;
                }

                if (!asw_skip && (asw.phase() == hero::core::AdaptAsyncSelf::Phase::Measure || asw.trialing())) {
                    const bool was_trial = asw.trialing();
                    const double asw_ms = std::chrono::duration<double, std::milli>(Clock::now() - taw0).count();
                    const auto act = asw.window(asw_ms, asw_wait_ms, a + 1);
                    if (act == hero::core::AdaptAsyncSelf::Action::ToAsync) {
                        ajob = std::make_unique<JobThread>();
                        std::fprintf(stderr, "hero serve: adaptive tier: the swaps held the windows up by %.1f%% (%.2f ms per "
                                             "token): trying the asynchronous tier for a while\n",
                                     100.0 * asw.wait_fraction(), asw.measure_ms_per_token());
                    } else if (act == hero::core::AdaptAsyncSelf::Action::ToBlocking) {
                        adapt_quiesce();
                        ajob.reset();
                        std::fprintf(stderr, "hero serve: adaptive tier: the asynchronous tier was slower (%.2f against "
                                             "%.2f ms per token): back to the blocking tier for this session\n",
                                     asw.trial_ms_per_token(), asw.measure_ms_per_token());
                    } else if (was_trial && asw.kept()) {
                        std::fprintf(stderr, "hero serve: adaptive tier: the asynchronous tier stays on (%.2f against %.2f ms "
                                             "per token)\n", asw.trial_ms_per_token(), asw.measure_ms_per_token());
                    }
                }
                if (!drafted) {
                    std::printf("ERR %s\n", err.c_str());
                    return 1;
                }
                if (gated_proposal && !eos && !initial_round)
                    source_policy.observe_committed(from_sfx, from_sfx ? T : std::min<int>(S_mtp, (int) std::min<int64_t>(S, o.max_context - p)),
                                                    a, sfx_match);
                if (gated_proposal && !eos && !initial_round && timed_round)
                    source_policy.defer_cost(std::max<int64_t>(p + T - 1, p + a + 1 + S_mtp), T,
                                             std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
                if (spec_cost && use_mtp && timed_round && !from_sfx) policy.observe_probs(dwin_s.data(), T_mtp - 1, a);
                if (timed_round && !eos && chain_n == 0)
                    policy.observe(from_sfx, T, a, sfx_match,
                                   std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
                else if (timed_round && !eos)
                    policy.observe_chain(T_mtp, chain_n, a, cm,
                                         std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
                if (eos) { finish = "stop"; break; }
                if (stop_req.load()) { finish = "cancel"; break; }
                x = outv[(size_t) a];
                p += a + 1;
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();

            if (!ver.wait_commit(err)) {
                std::printf("ERR %s\n", err.c_str());
                return 1;
            }
            if (dec_timing && dec_windows > 0) {
                const DecSnap d1 = dec_snap();
                const double w = (double) dec_windows, L = (double) g.n_layers;
                if (!pl_ran) {
                    const double dt_other = decode_ms - dt_adapt_wait - dt_run - dt_commit - dt_draft - dt_adapt_join;
                    std::fprintf(stderr,
                                 "hero decode timing: %lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window = "
                                 "adapt wait %.2f + verify %.2f (GPU-reach wait %.2f + per-layer host %.2f "
                                 "[plan %.2f actq %.2f jobs %.2f CPU %.2f] + stage %.2f) + commit/emit %.2f + "
                                 "draft %.2f + adapt join %.2f + other %.2f; per layer-window: CPU experts "
                                 "%.2f (%.2f entries), VRAM hits %.2f, PCIe %.2f; %.1f swaps/window\n",
                                 (long long) dec_windows, dec_T / w, produced_n / w, decode_ms / w, dt_adapt_wait / w,
                                 dt_run / w, (d1.wait - ds0.wait) / w, (d1.pool - ds0.pool) / w,
                                 (d1.plan - ds0.plan) / w, (d1.actq - ds0.actq) / w, (d1.jobs - ds0.jobs) / w,
                                 (d1.run - ds0.run) / w, (d1.host - ds0.host) / w, dt_commit / w, dt_draft / w,
                                 dt_adapt_join / w, dt_other / w, (d1.misses - ds0.misses) / (w * L),
                                 (d1.entries - ds0.entries) / (w * L), (d1.hits - ds0.hits) / (w * L),
                                 (d1.pcie - ds0.pcie) / (w * L), (double) ((ajob ? a_swapped : adapt_nswaps) - dt_sw0) / w);
                } else {
                    std::fprintf(stderr, "hero decode timing: %lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window = "
                                         "verify %.2f (GPU-reach wait %.2f + per-layer host %.2f [plan %.2f actq %.2f jobs %.2f "
                                         "CPU %.2f] + stage %.2f) + commit/emit %.2f + draft %.2f; per layer-window: CPU experts "
                                         "%.2f (%.2f entries), VRAM hits %.2f, PCIe %.2f; adapt wait %.2f join %.2f, %.1f swaps/window\n",
                                 (long long) dec_windows, dec_T / w, produced_n / w, decode_ms / w, dt_run / w,
                                 (d1.wait - ds0.wait) / w, (d1.pool - ds0.pool) / w, (d1.plan - ds0.plan) / w,
                                 (d1.actq - ds0.actq) / w, (d1.jobs - ds0.jobs) / w, (d1.run - ds0.run) / w,
                                 (d1.host - ds0.host) / w, dt_commit / w, dt_draft / w, (d1.misses - ds0.misses) / (w * L),
                                 (d1.entries - ds0.entries) / (w * L), (d1.hits - ds0.hits) / (w * L), (d1.pcie - ds0.pcie) / (w * L),
                                 dt_adapt_wait / w, dt_adapt_join / w, (double) ((ajob ? a_swapped : adapt_nswaps) - dt_sw0) / w);
                }
                if (aov)
                    std::fprintf(stderr, "hero decode adapt overlap: %lld windows took swaps still landing, a layer waited %.2f ms in all so far\n",
                                 (long long) aov_flips, ver.ms_gate);
                for (int st = 0; st < n_stages; ++st) {
                    const std::string pr = stage_ver(st).profile_report();
                    if (pr.empty()) continue;
                    if (st == 0) std::fprintf(stderr, "hero decode GPU stages (ms/window):%s\n", pr.c_str());
                    else std::fprintf(stderr, "hero decode GPU stages, stage %d (ms/window):%s\n", st, pr.c_str());
                }
            }
            if (drive.d.fs) std::fprintf(stderr, "hero serve: %s\n", drive.d.fs->report().c_str());
            if (!cancelled) {

                live.swap(consumed);
                live_imgs = imgs_below(req_imgs, (int64_t) live.size());
                live_ok = o.prompt_cache > 0 && req_ckpt;
                if (nf_hit) live_ok = false;
            } else if (!nf_hit && pp_exact && pp_reached > 0 && o.prompt_cache > 0 && req_ckpt &&
                       pp_reached <= (int64_t) cur.size()) {

                live.assign(cur.begin(), cur.begin() + pp_reached);
                live_imgs = imgs_below(req_imgs, pp_reached);
                live_ok = true;
                std::fprintf(stderr, "hero serve: cancelled request keeps its conversation: %lld tokens live\n",
                             (long long) pp_reached);
            }
            if (nib::config().recheck && nib::any_on() && !cancelled) {

                std::string rerr;
                int64_t bad_layer = -1;
                const auto rt0 = Clock::now();
                bool ok = nib_x.recheck(rerr, bad_layer);
                int64_t checked = nib_x.n;
                for (size_t i = 0; ok && i < nib_st.size(); ++i) {
                    ok = nib_st[i].recheck(rerr, bad_layer);
                    checked += nib_st[i].n;
                }
                if (!ok) {
                    std::fprintf(stderr, "hero serve: HERO_EXPERT_NIBBLE_RECHECK: %s\n", rerr.c_str());
                    if (bad_layer >= 0) nib::fatal(bad_layer, "HERO_EXPERT_NIBBLE_RECHECK", "a slot changed after the load");
                    std::fflush(stderr);
                    std::abort();
                }
                std::fprintf(stderr, "hero serve: HERO_EXPERT_NIBBLE_RECHECK: %lld 4-bit slots hash as at load (%.0f ms)\n",
                             (long long) checked, std::chrono::duration<double, std::milli>(Clock::now() - rt0).count());
            }
            static const bool state_hash = std::getenv("HERO_STATE_HASH") != nullptr;
            if (state_hash && !cancelled && o.prompt_cache > 0) {

                if (cudaDeviceSynchronize() != cudaSuccess) {
                    std::printf("ERR synchronizing state fingerprint\n");
                    return 1;
                }
                const int64_t L = (int64_t) live.size();
                const hero::kernels::QsaShapes qs = hero::core::qsa_shapes(g);
                bool hash_ok = true;
                std::array<uint8_t, 65536> hash_buffer;
                auto hash_dev = [&](const void* p, size_t bytes, uint64_t h) {
                    for (size_t offset = 0; hash_ok && offset < bytes;) {
                        const size_t n = std::min(hash_buffer.size(), bytes - offset);

                        if (cudaMemcpy(hash_buffer.data(), static_cast<const uint8_t*>(p) + offset, n, cudaMemcpyDefault) != cudaSuccess) {
                            hash_ok = false;
                            break;
                        }
                        h = fnv1a(hash_buffer.data(), n, h);
                        offset += n;
                    }
                    return h;
                };

                auto hash_cells = [&](const void* pool, int64_t per_cell, int64_t c0, int64_t c1, uint64_t h) {
                    const int64_t ps = qs.page_size;
                    for (int64_t pg = c0 / ps; pg * ps < c1; ++pg)
                        for (int64_t hd = 0; hd < qs.n_head_kv; ++hd) {
                            const int64_t a = std::max(c0, pg * ps) - pg * ps, e = std::min(c1, (pg + 1) * ps) - pg * ps;
                            const size_t off = (size_t) (((pg * qs.n_head_kv + hd) * ps + a) * per_cell);
                            h = hash_dev((const uint8_t*) pool + off, (size_t) ((e - a) * per_cell), h);
                        }
                    return h;
                };
                const ConvStateSizes z = conv_state_sizes(g, ss);
                uint64_t h_gdn = hash_dev(ss.gdn_state, z.gdn, 1469598103934665603ull);
                if (std::getenv("HERO_STATE_HASH_GDN") != nullptr && ss.gdn_alloc > 0) {
                    const size_t per = z.gdn / (size_t) ss.gdn_alloc;
                    std::string s;
                    char b[8];
                    for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
                        std::snprintf(b, sizeof(b), "%04llx ", (unsigned long long) (hash_dev((const uint8_t*) ss.gdn_state + i * per, per, 1469598103934665603ull) & 0xffff));
                        s += b;
                    }
                    std::fprintf(stderr, "hero serve: STATE_HASH_GDN %s\n", s.c_str());
                }
                uint64_t h_ple = hash_dev(ss.ple_hist, ss.ple_hist ? z.ple : 0, 1469598103934665603ull);
                uint64_t h_tail = 1469598103934665603ull, h_pool = h_tail, h_kv = h_tail, h_stale = h_tail;

                uint64_t h_dead = h_tail, h_pool_full = h_tail;
                const int64_t kvb = qs.head_dim, scb = (qs.head_dim / 64) * 2;

                auto kv_arrays = [&](const hero::core::QsaState& st) {
                    const bool h = st.kv_mode != 0;
                    std::vector<std::pair<const void*, int64_t>> a;
                    if (st.kv_q4) {
                        const int64_t q4b = (int64_t) hero::kernels::kv_q4_bytes_per_head((int) qs.head_dim);
                        a = {{h ? st.host.k_q4 : st.k_q4, q4b}, {h ? st.host.v_q4 : st.v_q4, q4b}};
                    } else if (st.kv_hybrid) {
                        const int64_t q4b = (int64_t) hero::kernels::kv_q4_bytes_per_head((int) qs.head_dim);
                        a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q4 : st.v_q4, q4b},
                             {h ? st.host.k_scale : st.k_scale, scb}};
                    } else if (st.kv_int8) {
                        a = {{h ? st.host.k_q : st.k_q, kvb}, {h ? st.host.v_q : st.v_q, kvb},
                             {h ? st.host.k_scale : st.k_scale, scb}, {h ? st.host.v_scale : st.v_scale, scb}};
                    } else {
                        a = {{h ? st.host.k_pool : st.k_pool, qs.head_dim * 2},
                             {h ? st.host.v_pool : st.v_pool, qs.head_dim * 2}};
                    }
                    return a;
                };
                const int64_t end_cell = std::min<int64_t>(((L + qs.page_size - 1) / qs.page_size) * qs.page_size,
                                                           ss.max_cells);
                for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                    const hero::core::QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
                    h_tail = hash_dev(st.idx_tail, z.tail, h_tail);
                    h_dead = hash_dev(st.idx_dead, z.dead, h_dead);
                    h_pool = hash_dev(st.idx_pooled, (size_t) (L / qs.idx_block) * qs.idx_dim * 4, h_pool);
                    h_pool_full = hash_dev(st.idx_pooled, (size_t) (L > 0 ? L / qs.idx_block + 1 : 0) * qs.idx_dim * 4,
                                           h_pool_full);

                    for (const auto& [pool, w] : kv_arrays(st)) {
                        h_kv = hash_cells(pool, w, 0, L, h_kv);
                        h_stale = hash_cells(pool, w, L, end_cell, h_stale);
                    }
                }
                uint64_t h_mtp = 1469598103934665603ull;
                if (use_mtp) {
                    const hero::core::QsaState& ms = mtp.kv_state();
                    const int64_t mL = std::min<int64_t>(L, ms.max_cells);
                    for (const auto& [pool, w] : kv_arrays(ms))
                        if (pool != nullptr) h_mtp = hash_cells(pool, w, 0, mL, h_mtp);
                }
                if (!hash_ok) {
                    std::printf("ERR reading state fingerprint\n");
                    return 1;
                }
                std::fprintf(stderr, "hero serve: STATE_HASH L=%lld gdn=%016llx ple=%016llx tail=%016llx pooled=%016llx "
                                     "kv=%016llx mtp=%016llx stale=%016llx dead=%016llx pooled_full=%016llx ple_prev=%d,%d\n", (long long) L,
                             (unsigned long long) h_gdn, (unsigned long long) h_ple, (unsigned long long) h_tail,
                             (unsigned long long) h_pool, (unsigned long long) h_kv, (unsigned long long) h_mtp,
                             (unsigned long long) h_stale, (unsigned long long) h_dead,
                             (unsigned long long) h_pool_full, ss.ple_prev[0], ss.ple_prev[1]);
            }
            const int64_t req_hits = drive.d.cache_hits - decode_hits0;
            const int64_t req_look = (drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused) - decode_look0;
            const int64_t req_offload = drive.d.offload_entries - offload0;

            const int64_t fresh = n - resume;
            const int64_t read_n = cancelled ? std::clamp<int64_t>(pp_reached - resume, 0, fresh) : fresh;

            char chain_txt[128] = "";
            if (o.lookup_chain > 0)
                std::snprintf(chain_txt, sizeof(chain_txt), " %lld %lld %lld %lld %lld", (long long) chain_ok,
                              (long long) chain_drafts, (long long) sfx_ok, (long long) sfx_drafts, (long long) dec_windows);
            if (yielded_at >= 0) std::printf("YIELDED %d %lld\n", yielded_slot, (long long) yielded_at);
            std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld%s chunk=%lld "
                        "experts_streamed=%lld\n",
                        (long long) produced_n,
                        (long long) n, prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                        (long long) resume, (long long) req_hits, (long long) req_look,
                        (long long) (src.ram_reads() - ram0), (long long) (src.file_reads() - files0),
                        (double) (src.file_read_bytes() - file_bytes0) / 1e6, (long long) read_n,
                        (long long) req_offload, chain_txt, (long long) req_chunk,
                        (long long) (sp.chain_experts_streamed() - streamed0));
            std::fflush(stdout);
            if (admit_slot >= 0) {
                bool cont = !cancelled && produced_n == 1 && admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                            (int64_t) live.size() == p;
                const auto tc0 = Clock::now();
                if (cont) park_slot(admit_slot);
                if (cont && !copy_to_slot(admit_slot, live, err)) {
                    std::fprintf(stderr, "hero serve: batch admission failed: %s\n", err.c_str());
                    bs[(size_t) admit_slot].cached = false;
                    cont = false;
                }
                const auto tc1 = Clock::now();
                if (cont) {
                    ver.set_slot_sampling(admit_slot, req_sp);
                    BSlot& sl = bs[(size_t) admit_slot];
                    if (ckpt_pool.on())
                        for (ConvCheckpoint& c : sl.checks) ckpt_pool.give(std::move(c));
                    sl = BSlot{};
                    const auto tc2 = Clock::now();
                    sl.active = true;
                    sl.x = x;
                    sl.p = p;
                    sl.produced = 1;
                    sl.max_new = admit_max_new;
                    sl.t0 = Clock::now();
                    sl.ids = live;
                    if (batch_mtp) {
                        int nd = 1;
                        if (!slot_mtp[(size_t) admit_slot]->draft_first(1, ver.final_R_all(), sl.x,
                                                                        sl.p - 1, sl.draft.data(), err, nullptr,
                                                                        piped_mtp ? (float) o.spec_min_p : 0.0f, &nd)) {
                            std::fprintf(stderr, "hero batch: MTP admission for slot %d failed: %s\n",
                                         admit_slot, err.c_str());
                            return 1;
                        }
                        sl.n_drafts = std::max(1, nd);
                        sl.draft_ready = true;
                    }
                    sl.cvec = cvec_cached;
                    sl.img = !live_imgs.empty();
                    const ConvCheckpoint* best = nullptr;
                    size_t best_at = 0;
                    for (size_t i = 0; i < checks.size(); ++i) {
                        const ConvCheckpoint& c = checks[i];
                        if (c.ids.size() < live.size() && (best == nullptr || c.ids.size() > best->ids.size()) &&
                            std::equal(c.ids.begin(), c.ids.end(), live.begin())) {
                            best = &c;
                            best_at = i;
                        }
                    }
                    bool best_lent = false;

                    if (lent_slot >= 0 && lent_slot != admit_slot && (best == nullptr || (int64_t) best->ids.size() < resume))
                        for (const ConvCheckpoint& c : bs[(size_t) lent_slot].checks)
                            if ((int64_t) c.ids.size() == resume && c.ids.size() < live.size() &&
                                std::equal(c.ids.begin(), c.ids.end(), live.begin())) {
                                best = &c;
                                best_lent = true;
                            }

                    const bool move_best = slot_ckpt_move_env() && best != nullptr && !best_lent && !sl.img &&
                                           !best->pinned && ((turn_at > 0 && (int64_t) best->ids.size() == turn_at) ||
                                            (int64_t) best->ids.size() == moved_in);
                    const auto tc3 = Clock::now();
                    if (move_best) {
                        sl.checks.push_back(std::move(checks[best_at]));
                        checks.erase(checks.begin() + (std::ptrdiff_t) best_at);
                    } else if (best != nullptr && !sl.img) {
                        if (ckpt_pool.on()) {
                            ConvCheckpoint c = ckpt_pool.take();
                            c = *best;
                            sl.checks.push_back(std::move(c));
                        } else {
                            sl.checks.push_back(*best);
                        }
                    }
                    const auto tc4 = Clock::now();
                    std::fprintf(stderr, "hero batch: slot %d takes %lld tokens (copied in %.1f ms)\n", admit_slot,
                                 (long long) live.size(), std::chrono::duration<double, std::milli>(tc4 - tc0).count());
                    if (trace) {
                        auto span = [](Clock::time_point a, Clock::time_point b) {
                            return std::chrono::duration<double, std::milli>(b - a).count();
                        };
                        const double ck = req_times.sync_ms + req_times.save_ms + req_times.evict_ms;
                        std::fprintf(stderr, "hero trace: admission of slot %d: drain %.1f, prompt %.1f (read %.1f, "
                                             "windows %.1f, %d checkpoint(s) %.1f = sync %.1f + save %.1f + evict %.1f, "
                                             "rest %.1f), first window %.1f, slot copy %.1f, slot freed %.1f, "
                                             "checkpoint copy %.1f%s\n", admit_slot, adm_drain_ms, prompt_ms,
                                     req_times.read_ms, req_times.windows_ms, req_times.ckpts, ck, req_times.sync_ms,
                                     req_times.save_ms, req_times.evict_ms,
                                     prompt_ms - req_times.read_ms - req_times.windows_ms - ck, decode_ms, span(tc0, tc1),
                                     span(tc1, tc2), span(tc3, tc4), move_best ? " (moved)" : "");
                    }
                }
                std::printf("BADM %d %d\n", admit_slot, cont ? 1 : 0);
                if (trace && piped && cont) {
                    rows_wait = "the admission";
                    rows_wait_t = Clock::now();
                }
                adm_drain_ms = 0.0;
                std::fflush(stdout);
                admit_slot = -1;
            }
            if (drive.routing != nullptr) std::fflush(drive.routing);

            char read_txt[64];
            if (cancelled)
                std::snprintf(read_txt, sizeof(read_txt), "%lld of %lld", (long long) read_n, (long long) fresh);
            else
                std::snprintf(read_txt, sizeof(read_txt), "%lld", (long long) fresh);
            std::fprintf(stderr, "hero serve: prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), "
                                 "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s\n",
                         (long long) n, (long long) resume, read_txt, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * read_n / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                         decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0, (long long) draft_accepted,
                         (long long) draft_offered, checks.size(), cancelled ? " (cancelled)" : "");
            if (serve_adapt_drain_ms >= 1.0)
                std::fprintf(stderr, "hero serve: the request first waited %.0f ms for the adaptive tier's round in flight\n",
                             serve_adapt_drain_ms);

            if (req_look > 0) {
                char off[160] = "";
                if (req_offload > 0)
                    std::snprintf(off, sizeof off, "; %lld more read by the GPU over PCIe or from another GPU (%.1f%% of "
                                  "all %lld routed)", (long long) req_offload,
                                  100.0 * (double) req_offload / (double) (req_look + req_offload),
                                  (long long) (req_look + req_offload));
                std::fprintf(stderr, "hero serve: decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)%s\n",
                             100.0 * (double) req_hits / (double) req_look,
                             (long long) req_hits, (long long) req_look, off);
            }
            if (drive.d.pcie_model.on) {
                const hero::core::PcieModel& pm = drive.d.pcie_model;
                std::fprintf(stderr, "hero serve: %s: CPU %.0f us + %.1f an expert + %.1f a PCIe one, GPU %.0f us + %.1f a "
                                     "hit + %.1f a PCIe expert (%s)\n", pm.hero ? "hero model" : "pcie model",
                             1000 * pm.a, 1000 * pm.c, 1000 * pm.d, 1000 * pm.g0, 1000 * pm.gv, 1000 * pm.g,
                             pm.ready() ? "in use" : "still fitting");
            }
            if (drive.d.tail_experts > 0)
                std::fprintf(stderr, "hero serve: route tail skip: %lld missed experts skipped (%lld entries) since the "
                                     "start\n", (long long) drive.d.tail_experts, (long long) drive.d.tail_skipped);

            if (src.complement_ready())
                std::fprintf(stderr, "hero serve: resident RAM: %.2f GiB of experts in RAM, %lld exchanged with the "
                                     "VRAM tier, %lld blob reads from the file\n",
                             (double) src.resident_bytes() / 1073741824.0, (long long) src.exchanges(),
                             (long long) src.file_reads());
            if (ram_adapt2.on)
                std::fprintf(stderr, "hero serve: resident RAM (HERO_RAM_ADAPT2): %lld promotions read on the I/O thread, "
                                     "%lld installed, %lld skipped at the install (%lld of them: the GPU tier took one of the pair)\n",
                             (long long) src.ram_staged_reads(),
                             (long long) ram_adapt2.installed, (long long) (src.ram_install_skips() + src.ram_install_gpu()), (long long) src.ram_install_gpu());
            if (src.ram_adapts() > 0)
                std::fprintf(stderr, "hero serve: resident RAM: %lld experts moved in in place of unused ones, %lld of "
                                     "them out of a stage buffer (HERO_RAM_ADAPT)\n", (long long) src.ram_adapts(),
                                     (long long) src.ram_staged());
            if (ajob)
                std::fprintf(stderr, "hero serve: asynchronous adaptive tier: %lld rounds, %lld experts swapped in, "
                                     "%.1f ms per round (start to flip, between windows)",
                             (long long) a_rounds, (long long) a_swapped, a_rounds > 0 ? a_ms / (double) a_rounds : 0.0);
            if (ajob) {
                if (a_arena)
                    std::fprintf(stderr, " (arena, copy-in only, batch %zu, wait %d, pick %s %.2f ms/round)\n", a_batch,
                                 (int) a_wait, a_inline ? "inline" : "on the job", a_rounds > 0 ? a_pick_ms / (double) a_rounds : 0.0);
                else
                    std::fprintf(stderr, "\n");
            }
            if (src.exchange_rotation())
                std::fprintf(stderr, "hero serve: exchange rotation: %llu blocks, %llu host memcpy bytes avoided (cumulative payload)\n",
                             (unsigned long long)src.rotated_exchanges(),
                             (unsigned long long)src.avoided_exchange_copy_bytes());

            if (srcp == &src) {
                std::fprintf(stderr, "hero serve: expert tiers: GPU %lld hits this request; since the start RAM %lld blobs, files %lld blobs "
                                     "%.1f MB read%s\n", (long long) req_hits, (long long) src.ram_reads(),
                             (long long) src.file_reads(), (double) src.file_read_bytes() / 1e6,
                             src.gguf_mode() ? " (the GGUF in place)" : "");

                static hero::platform::ProcIo io_prev;
                static hero::core::FileExpertSource::IoCounters ic_prev;
                static uint64_t fb_prev = 0;
                const hero::platform::ProcIo io_now = hero::platform::proc_io_sample();
                const hero::core::FileExpertSource::IoCounters ic = src.io_counters();
                const uint64_t fb = src.file_read_bytes();
                if (io_now.valid) {
                    std::fprintf(stderr, "hero serve: file tier I/O this request: the OS read %.1f MB from storage (%llu major faults) for "
                                         "%.1f MB of expert reads", (double) (io_now.read_bytes - io_prev.read_bytes) / 1e6,
                                 (unsigned long long) (io_now.major_faults - io_prev.major_faults), (double) (fb - fb_prev) / 1e6);
                    if (src.io_stats())
                        std::fprintf(stderr, "; page cache held %.1f MB at the read, not %.1f MB",
                                     (double) (ic.cached_bytes - ic_prev.cached_bytes) / 1e6,
                                     (double) (ic.uncached_bytes - ic_prev.uncached_bytes) / 1e6);
                    if (src.io_prefetch())
                        std::fprintf(stderr, "; io prefetch: %llu read ahead (%.1f MB by pread), %llu used, %llu unused, %llu skipped "
                                             "(cached), %llu dropped; decode waited %.1f ms in %llu fetches",
                                     (unsigned long long) (ic.pf_read_blobs - ic_prev.pf_read_blobs),
                                     (double) (ic.pread_bytes - ic_prev.pread_bytes) / 1e6,
                                     (unsigned long long) (ic.pf_used - ic_prev.pf_used),
                                     (unsigned long long) (ic.pf_unused - ic_prev.pf_unused),
                                     (unsigned long long) (ic.pf_resident_skips - ic_prev.pf_resident_skips),
                                     (unsigned long long) (ic.pf_dropped - ic_prev.pf_dropped),
                                     (double) (ic.crit_us - ic_prev.crit_us) / 1e3,
                                     (unsigned long long) (ic.crit_n - ic_prev.crit_n));
                    if (src.io_prefetch() && src.gate_on())
                        std::fprintf(stderr, "; decode gate: cache room %.2f of the experts, read-ahead used %.0f%%, page cache "
                                             "held %.0f%% of the decode's reads (EWMA), %s, closed in %lld windows so far, %lld flips",
                                     src.gate_ratio(), 100.0 * src.gate_useful(), 100.0 * std::max(0.0, src.gate_held()),
                                     src.gate_open() ? "open" : "closed", (long long) src.gate_closed_windows(),
                                     (long long) src.gate_flips());
                    if (src.io_prefetch())
                        std::fprintf(stderr, "; read ahead %.1f MB, %.1f MB of it used; %llu late, %llu not admitted (confidence), "
                                             "%llu (budget %.0f MB/window)",
                                     (double) (ic.pf_bytes - ic_prev.pf_bytes) / 1e6,
                                     (double) (ic.pf_used_bytes - ic_prev.pf_used_bytes) / 1e6,
                                     (unsigned long long) (ic.pf_late - ic_prev.pf_late),
                                     (unsigned long long) (ic.pf_rej_conf - ic_prev.pf_rej_conf),
                                     (unsigned long long) (ic.pf_rej_budget - ic_prev.pf_rej_budget),
                                     (double) ic.pf_budget_bytes / 1048576.0);
                    std::fprintf(stderr, "\n");
                    io_prev = io_now;
                    ic_prev = ic;
                    fb_prev = fb;
                }
            }
            static const bool cold_log = std::getenv("HERO_COLD_OVERLAP") != nullptr || std::getenv("HERO_IO_STATS") != nullptr;
            if (drive.d.cold_mode != 0 && cold_log) {
                static hero::core::ExpertDispatch cp;
                const hero::core::ExpertDispatch& c = drive.d;
                const double nl = (double) std::max<int64_t>(1, c.cold_layers - cp.cold_layers);
                std::fprintf(stderr, "hero serve: cold reads (HERO_COLD_OVERLAP=%d) this request: %lld experts from the mapping "
                                     "directly; %lld layers with a blob to "
                                     "read (%lld such experts, %lld ready beside them, %lld pool batches); per such layer: "
                                     "R %.3f ms, C_r %.3f ms, C_c %.3f ms, the decode waited %.3f ms; total waited %.1f ms, min(R, C_r) %.1f ms\n",
                             c.cold_mode, (long long) (c.cold_zc - cp.cold_zc), (long long) (c.cold_layers - cp.cold_layers),
                             (long long) (c.cold_pending - cp.cold_pending), (long long) (c.cold_ready - cp.cold_ready),
                             (long long) (c.cold_batches - cp.cold_batches),
                             (c.ms_cold_r - cp.ms_cold_r) / nl, (c.ms_cold_cr - cp.ms_cold_cr) / nl,
                             (c.ms_cold_cc - cp.ms_cold_cc) / nl, (c.ms_cold_wait - cp.ms_cold_wait) / nl,
                             c.ms_cold_wait - cp.ms_cold_wait, c.ms_cold_hide - cp.ms_cold_hide);
                cp.cold_layers = c.cold_layers; cp.cold_pending = c.cold_pending; cp.cold_ready = c.cold_ready; cp.cold_zc = c.cold_zc;
                cp.cold_batches = c.cold_batches; cp.ms_cold_r = c.ms_cold_r; cp.ms_cold_cr = c.ms_cold_cr;
                cp.ms_cold_cc = c.ms_cold_cc; cp.ms_cold_wait = c.ms_cold_wait; cp.ms_cold_hide = c.ms_cold_hide;
            }

            if (static const bool st_timing = std::getenv("HERO_SPLIT_TIMING") != nullptr; st_timing)
                for (int st = 0; st < n_stages; ++st) {
                    const hero::core::Verifier& v = stage_ver(st);
                    const double w = v.windows > 0 ? (double) v.windows : 1.0;
                    std::fprintf(stderr, "hero serve: stage %d: %lld windows; per window: wait for the GPU %.3f ms, "
                                         "pool + plan %.3f ms, host staging %.3f ms, commit %.3f ms\n", st,
                                 (long long) v.windows, v.ms_wait / w, v.ms_pool / w, v.ms_host / w, v.ms_commit / w);
                }
            if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {

                uint64_t miss = 0, look = 0;
                bool over = false;
                for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                    const hero::kernels::KvStreamCounters c =
                        hero::kernels::kv_stream_counters(ss.qsa_states[ss.qsa_ord0 + j].map);
                    miss += c.misses; look += c.lookups; over = over || c.overflow;
                }
                std::fprintf(stderr, "hero serve: KV streaming: %.2f%% of %llu block reads hit VRAM, %.1f MiB read "
                                     "from RAM%s\n", look ? 100.0 * (double) (look - miss) / (double) look : 100.0,
                             (unsigned long long) look, (double) miss * 4224.0 / 1048576.0,
                             over ? " - OVERFLOW (too few resident cells)" : "");
            }
            if (sfx_windows > 0)
                std::fprintf(stderr, "hero serve: suffix drafts: %lld windows, %lld of %lld drafts accepted\n",
                             (long long) sfx_windows, (long long) sfx_ok, (long long) sfx_drafts);
            if (o.lookup_chain > 0)
                std::fprintf(stderr, "hero serve: lookup chain: %lld of %lld windows, %lld of %lld chained drafts accepted\n",
                             (long long) chain_windows, (long long) dec_windows, (long long) chain_ok, (long long) chain_drafts);
            if (std::getenv("HERO_SPEC_DEPTH") != nullptr)
                std::fprintf(stderr, "hero serve: spec depth: accepted/tested %lld/%lld %lld/%lld %lld/%lld %lld/%lld %lld/%lld\n",
                             (long long) dp_ok[0], (long long) dp_tested[0], (long long) dp_ok[1], (long long) dp_tested[1],
                             (long long) dp_ok[2], (long long) dp_tested[2], (long long) dp_ok[3], (long long) dp_tested[3],
                             (long long) dp_ok[4], (long long) dp_tested[4]);
            if (hero::core::MtpDrafter::top2_env())
                std::fprintf(stderr, "hero serve: mtp top2: rejected/runner-up by depth %lld/%lld %lld/%lld %lld/%lld %lld/%lld "
                                     "of %lld windows\n", (long long) t2_rej[0], (long long) t2_hit[0], (long long) t2_rej[1],
                             (long long) t2_hit[1], (long long) t2_rej[2], (long long) t2_hit[2], (long long) t2_rej[3],
                             (long long) t2_hit[3], (long long) dec_windows);
            for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
                std::fprintf(stderr, "hero serve: CUDA%d: %lld expert entries, %lld active layer launches, %.1f MiB returned "
                                     "(%.1f MiB with full rows) in this request; host %.0f ms staging+launching, %.0f ms "
                                     "waiting for it in this request\n", r + 1,
                             (long long) (remote_experts[(size_t) r].computed() - remote_before[(size_t) r]),
                             (long long) (remote_experts[(size_t) r].launched_layers() - launches_before[(size_t) r]),
                             (double) (remote_experts[(size_t) r].returned_bytes() - compact_before[(size_t) r]) / 1048576.0,
                             (double) (remote_experts[(size_t) r].full_row_bytes() - full_before[(size_t) r]) / 1048576.0,
                             remote_experts[(size_t) r].ms_begin() - begin_before[(size_t) r],
                             remote_experts[(size_t) r].ms_wait() - wait_before[(size_t) r]);
            if (prefill_helper_src) {
                const uint64_t blobs = prefill_helper_src->helper_blobs(), bytes = prefill_helper_src->helper_bytes();
                std::fprintf(stderr, "hero serve: prefill helper source: %lld blobs / %.1f MiB taken from a helper's "
                                     "cache in this request\n",
                             (long long) (blobs - helper_blobs_before), (double) (bytes - helper_bytes_before) / 1048576.0);
                helper_blobs_before = blobs;
                helper_bytes_before = bytes;
            }
        }
        save_profile("exit");
#if defined(HERO_GPU_METAL)

        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(0);
#endif
        return 0;
    }

    int64_t pos_start = 0;
    int64_t spec_pos = hero::spec::kSpecNotStarted;
    hero::prefill::Prefill prefill;

    hero::prefill::Prefill::arm_cpu_share(!multi_gpu && !o.no_pool,
        !multi_gpu && !o.no_pool && o.batch <= 0 &&
        hero::prefill::share_rules::default_share_has_work((int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert)) &&
        share_default_ok());
    bool kvg_started = false;
    double prefill_batched_ms = 0;
    std::FILE* final_r = o.dump_final_r.empty() ? nullptr : std::fopen(o.dump_final_r.c_str(), "wb");
    std::vector<float> final_r_host(final_r ? (size_t) (g.hc * g.n_embd) : 0);
    std::vector<std::pair<int32_t, int32_t>> lent;
    const int64_t n_batched = (o.prefill_until > 0 && o.prefill_until < n_prompt - 1) ? o.prefill_until : n_prompt - 1;
    if (o.prefill_chunk > 0 && n_prompt > 1) {
        void* borrow = nullptr;
        uint64_t borrow_bytes = 0;
        if (!o.no_prefill_borrow && !host_res.empty() && d_res != nullptr) {
            int64_t chunk = o.prefill_chunk;
            const int64_t chunk_in = chunk;
            int64_t k = plan_lend(chunk);
            if (k > 0 && o.prefill_auto && n_batched > 1024) {
                const int64_t vram_chunk = chunk;
                chunk = host_plan_chunk(
                    chunk, (uint64_t) std::max<int64_t>(0, (int64_t) xcache.bytes()), xcache.slots(),
                    [&](int64_t c) {
                        const int64_t kk = lend_slots(c);
                        return kk + 128 <= xcache.slots() && kk * 100 <= kAutoLendPct * xcache.slots();
                    },
                    [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                        slots = lend_slots(c);
                        bytes = bytes_from_slots(slots);
                    },
                    [&](int64_t) { return hero::prefill::Prefill::ring_cap_for(4096); },
                    [&] { int64_t c2 = chunk_in; (void) plan_lend(c2); }, n_batched);
                if (chunk != vram_chunk) {

                    if (request_chunk(n_batched, std::numeric_limits<int64_t>::max() / 2) <= vram_chunk) {
                        chunk = vram_chunk;
                        int64_t c2 = chunk_in;
                        (void) plan_lend(c2);
                    } else {
                        chunk = std::min(vram_chunk, planned_chunk(n_batched, vram_chunk, chunk));
                    }
                    k = lend_slots(chunk);
                }
            }
            const int64_t request_sized = equal_chunk(n_batched, chunk);
            if (k > 0 && request_sized < chunk) {
                chunk = request_sized;
                k = lend_slots(chunk);
                if (k + 128 > xcache.slots()) k = 0;
                if (!o.prefill_auto) o.prefill_chunk = chunk;
            }
            if (o.prefill_auto) {
                o.prefill_chunk = k > 0 ? chunk : request_chunk(n_batched, 1024);
                std::fprintf(stderr, "hero generate: prompt chunk auto: %lld tokens\n", (long long) o.prefill_chunk);
            } else if (chunk != o.prefill_chunk) {
                k = 0;
            }
            if (k > 0 && nib::any_on()) {
                std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE refuses the start: the prompt path would borrow %lld "
                                     "cache slots (--no-prefill-borrow keeps its own buffers)\n", (long long) k);
                return 1;
            }
            const int64_t blob = (int64_t) hero::kernels::cpu::expert_layout().max_blob;
#if defined(HERO_GPU_METAL)
            k = 0;
#endif
            if (k > 0) {
                const int32_t first = (int32_t) (xcache.slots() - k);

                kvg_started = true;
                kvg_start(first);
                if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= first) {
                        lent.emplace_back((int32_t) i, host_res[i]);
                        host_res[i] = hero::core::kNotResident;
                    }
                res_put(d_res);
                borrow = xcache.device_slot(first);
                borrow_bytes = xcache.slot_offsets() ? (uint64_t) (xcache.bytes() - (int64_t) xcache.slot_offsets()[first])
                                                     : (uint64_t) k * (uint64_t) blob;
                std::fprintf(stderr, "hero generate: prompt path borrows %lld cache slots (%.2f GiB)\n", (long long) k,
                             (double) borrow_bytes / 1073741824.0);
            }
        }
        if (borrow == nullptr)
            std::fprintf(stderr, "hero generate: prompt path allocates its own buffers (no cache slots to borrow)\n");
        if (!multi_gpu && !o.no_pool) prefill.set_cpu_pool(&pool);
        if (!prefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                          host_res.empty() ? nullptr : host_res.data(), o.prefill_chunk, main_cs, err, borrow,
                          borrow_bytes)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        if (!o.mtp.empty()) {
            if (!mtp.bind(wt, &native_head, nullptr, err)) {
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
            prefill.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& e) -> bool {
                if (mtp.cell_floor_enabled() && prefill.kva_floor() > mtp.cell_floor()) mtp.set_cell_floor(prefill.kva_floor());

                std::vector<int32_t> nxt((size_t) T);
                for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = (int32_t) o.tokens[(size_t) (p0 + t + 1)];
                if (prefill.draft_kv(mtp, R_rows, nxt.data(), T, p0, e)) return true;
                return e.empty() && mtp.prefill(R_rows, nxt.data(), T, p0, e);
            };
        }
#if defined(HERO_HAVE_DFLASH2)
        if (use_df2) {
            df2.reset();
            prefill.set_taps(df2.tap_layers(), std::max<int64_t>(0, n_prompt - 2047), 2048);
            prefill.on_taps = [&](const float* taps, int64_t rows, int64_t pos0, std::string& e) -> bool { return df2.context(taps, rows, pos0, e); };
        }
#endif
        if (!kvg_started) {
            kvg_started = true;
            kvg_start(xcache.slots());
            if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;
        }
        const Clock::time_point tp0 = Clock::now();
        if (!prefill.run(o.tokens.data(), n_batched, 0, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }

        if (!lent.empty()) {
            const Clock::time_point tr = Clock::now();
            for (const auto& [i, slot] : lent) {
                const uint8_t* b = srcp->blob_stable(i / g.n_expert, i % g.n_expert);
                const int64_t nb = (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
                if (b == nullptr || !(refill_blocking() ? xcache.fill_slot_blocking(slot, b, err, nb)
                                                        : xcache.fill_slot_queued(slot, b, err, nb))) {
                    std::fprintf(stderr, "hero generate: refilling a lent slot failed: %s\n", err.c_str());
                    return 1;
                }
                if (!refill_blocking()) srcp->note_async_read(b, nullptr);
                host_res[(size_t) i] = slot;
            }
            if (!xcache.sync_queued(err)) {
                std::fprintf(stderr, "hero generate: refilling the lent slots failed: %s\n", err.c_str());
                return 1;
            }
#if defined(_WIN32)
            for (const auto& [i, slot] : lent)
                srcp->release(i / g.n_expert, i % g.n_expert);
#endif
            res_put(d_res);
            std::fprintf(stderr, "hero generate: %zu lent slots refilled in %.1f ms\n", lent.size(),
                         std::chrono::duration<double, std::milli>(Clock::now() - tr).count());
        }
#if defined(HERO_HAVE_DFLASH2)
        prefill.clear_taps();
#endif
        prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        prefill_ms += prefill_batched_ms;
        pos_start = n_batched;
        tok = o.tokens[(size_t) pos_start];

        ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
        ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
        const hero::prefill::PrefillStats& ps = prefill.stats();
        std::fprintf(stderr, "hero generate: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                             "streamed %lld (%lld by DMA, host %.1f ms), resident %lld, on the CPU %lld (share %.2f); PLE %.1f ms\n",
                     (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                     ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0, (long long) ps.experts_streamed,
                     (long long) ps.experts_dma, ps.ms_experts_host, (long long) ps.experts_resident,
                     (long long) ps.experts_cpu, ps.cpu_share, ps.ms_ple);
        if (ps.experts_direct > 0)
            std::fprintf(stderr, "hero generate: prompt MMQ read %lld of the %lld resident experts in their slots "
                                 "(HERO_MMQ_DIRECT)\n", (long long) ps.experts_direct, (long long) ps.experts_resident);
    }

    if (!kvg_started) {
        kvg_started = true;
        kvg_start(xcache.slots());
        if (!kvg_ensure(n_prompt + o.max_new + 64, [] { cudaDeviceSynchronize(); })) return 1;
    }
    const auto stop_tokens = o.stop_eos ? std::span<const int64_t>(o.eos_ids) : std::span<const int64_t>{};
    const auto decode_token = [&](const fulcrum::Step& step, int32_t& next) {
        const int64_t pos = step.position;
        const int64_t tok = step.token;
        const Clock::time_point t0 = Clock::now();

        ss.ple_token = (int32_t) tok;
        Clock::time_point tp = Clock::now();

        if (ss.ple.ready() && !hero::core::ple_issue_token(ss.ple, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return false;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (!put_input(tok, pos)) return false;
        {
            const Clock::time_point n = Clock::now();
            ms_embed += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        if (ss.ple.ready() && !hero::core::ple_finish_token(ss.ple, token_stream, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return false;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_ple += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (pos % 256 == 0 || pos + 1 >= n_prompt - 1)
            std::fprintf(stderr, "hero generate: position %lld, token %lld%s\n", (long long) pos, (long long) tok,
                         pos < n_prompt ? " (prompt)" : "");

        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        err.clear();
        if (o.no_capture) {
            if (!hero::core::session_token(wt, g, pos, 0, ss, d_parts, main_cs,
                                             o.sync_every_layer, err)) {
                std::fprintf(stderr, "hero generate: session_token: %s\n", err.c_str());
                return false;
            }
        } else {
            hero::core::doorbell_reset(db);
            if (tgraph.captured) {
                if (!hero::core::session_run_token(g, pos, 0, ss, tgraph, pool_fn, pool_user,
                                                     loop_scratch.y_miss, main_cs, err)) {
                    std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                    return false;
                }
            } else if (!hero::core::session_loop(g, pos, 0, ss, gr, pool_fn, hit_fn, pool_user, true, main_cs,
                                        err, layer_stage, &loop_scratch)) {
                std::fprintf(stderr, "hero generate: session_loop: %s\n", err.c_str());
                return false;
            }
        }
        if (final_r != nullptr) {
            cudaMemcpy(final_r_host.data(), ss.R, final_r_host.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const int64_t posrec[2] = {pos, tok};
            std::fwrite(posrec, sizeof posrec, 1, final_r);
            std::fwrite(final_r_host.data(), sizeof(float), final_r_host.size(), final_r);
        }
        if (drive.d.failed) {
            std::fprintf(stderr, "hero generate: the expert pool failed at layer %lld expert %lld: %s\n",
                         (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                         drive.d.fail ? drive.d.fail : "(no message)");
            return false;
        }
        {

            const Clock::time_point n = Clock::now();
            ms_layers += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }

        if (layer_dump != nullptr) std::fwrite(layer_stage, sizeof(float), layer_floats, layer_dump);
        if (half_dump != nullptr) {
            std::fwrite(half_stage, sizeof(float), (size_t) g.n_layers * (size_t) half_stride, half_dump);
        }
        if (!run_head(token_stream)) {
            std::fprintf(stderr, "hero generate: lm_head: %s\n", err.c_str());
            return false;
        }

        if (!o.stream_token && cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero generate: the device faulted in lm_head at position %lld: %s\n",
                         (long long) pos, cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        {
            const Clock::time_point n = Clock::now();
            ms_head += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }
        const bool emit_logits = dump != nullptr &&
            hero::program::logits_selection::selected(pos, dump_positions, o.logits_stride);
        const bool read_logits = !o.stream_token || o.check_logits || emit_logits;
        if (read_logits && (cudaMemcpyAsync(logits.data(), d_logits, (size_t) n_vocab * 4,
                                           cudaMemcpyDeviceToHost, (cudaStream_t) token_stream) != cudaSuccess ||
                            cudaStreamSynchronize((cudaStream_t) token_stream) != cudaSuccess)) {
            std::fprintf(stderr, "hero generate: reading the logits back failed\n");
            return false;
        }
        int bad = 0;
        if (read_logits) for (float v : logits) if (!std::isfinite(v)) ++bad;
        if (bad != 0) {
            std::fprintf(stderr, "hero generate: %d of %lld logits are not finite at position %lld\n", bad,
                         (long long) n_vocab, (long long) pos);
            return false;
        }

        if (emit_logits && !hdr_written && std::fwrite(hdr, sizeof hdr, 1, dump) != 1) {
            std::fprintf(stderr, "hero generate: cannot write logits header\n");
            std::fclose(dump);
            return false;
        }
        if (emit_logits) hdr_written = true;
        if (emit_logits && std::fwrite(logits.data(), sizeof(float), (size_t) n_vocab, dump) != (size_t) n_vocab) {
            std::fprintf(stderr, "hero generate: cannot write logits at position %lld\n", (long long) pos);
            std::fclose(dump);
            return false;
        }
        {

            const Clock::time_point n = Clock::now();
            ms_readback += std::chrono::duration<double, std::milli>(n - tp).count();
            tp = n;
        }


        sp.counter = (uint64_t) pos;
        hero::kernels::sample_tokens(d_logits, 1, (int) n_vocab, nullptr, 0, sp, d_next, token_stream);
        if (cudaMemcpyAsync(&next, d_next, sizeof(int), cudaMemcpyDeviceToHost,
                            (cudaStream_t) token_stream) != cudaSuccess ||
            cudaStreamSynchronize((cudaStream_t) token_stream) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: reading the sampled token back failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            return false;
        }

        if (o.native_flash_attn_short) for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            const int64_t i = ss.qsa_ord0 + j;
            const int32_t status = ss.qsa_states[i].host_step[hero::kernels::kStepCount];
            if (status != 0) {
                std::fprintf(stderr, "hero generate: native attention status %d at QSA layer %lld, position %lld\n",
                             status, (long long) i, (long long) pos);
                return false;
            }
        }
        if (next < 0 || next >= n_vocab) {
            std::fprintf(stderr, "hero generate: the sampler returned %d, outside 0..%lld\n", next,
                         (long long) (n_vocab - 1));
            return false;
        }
        {

            const Clock::time_point n = Clock::now();
            ms_sample += std::chrono::duration<double, std::milli>(n - tp).count();
            ++phase_tokens;
        }

        if (pos >= n_prompt - 1) total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        else prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (pos == n_prompt - 1) ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();

        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tok;
        return true;
    };

    if (native_pack) {
        spec_pos = pos_start;
    } else {
        const fulcrum::Request request{o.tokens, o.spec > 0 ? 1 : o.max_new, o.max_context, stop_tokens, pos_start};
        const auto result = fulcrum::generate(request, decode_token, [&](int32_t token) {
            produced.push_back(token);
            return true;
        });
        if (result.finish == fulcrum::Finish::BackendError) return 1;
        if (result.finish == fulcrum::Finish::InvalidRequest || result.finish == fulcrum::Finish::ContextFull) {
            std::fprintf(stderr, "hero generate: invalid request or exhausted context at position %lld\n",
                         (long long) result.next_position);
            return 2;
        }
        tok = result.next_token;
        if (o.spec > 0) spec_pos = result.next_position;
    }

    const bool ended = o.stop_eos && !produced.empty() &&
                       std::find(o.eos_ids.begin(), o.eos_ids.end(), produced.back()) != o.eos_ids.end();
    if (hero::spec::spec_loop_runs(spec_pos, (int64_t) produced.size(), o.max_new, ended)) {
        auto read_ids = [](const std::string& path, std::vector<int64_t>& ids) {
            std::ifstream in(path);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            return (bool) in && parse_i64_list(text.c_str(), ids, e);
        };
        std::vector<int64_t> oracle, follow;
        if (!o.spec_oracle.empty() && !read_ids(o.spec_oracle, oracle)) {
            std::fprintf(stderr, "hero generate: cannot read --spec-oracle %s\n", o.spec_oracle.c_str());
            return 2;
        }
        if (!o.spec_follow.empty() && !read_ids(o.spec_follow, follow)) {
            std::fprintf(stderr, "hero generate: cannot read --spec-follow %s\n", o.spec_follow.c_str());
            return 2;
        }

        const int64_t max_new = follow.empty() ? o.max_new : std::min<int64_t>(o.max_new, (int64_t) follow.size());
        int64_t follow_differ = 0, follow_emitted = 0;
        if (thits.d_res == nullptr) {
            std::fprintf(stderr, "hero generate: --spec needs the device residency table (--expert-profile, "
                                 "--expert-cache and the token graph)\n");
            return 2;
        }
        mem_mark("the head and the prompt path");
        hero::core::Verifier ver;
        hero::core::VerifyHits vh;
        vh.d_res = thits.d_res;
        vh.h_res = host_res.empty() ? nullptr : host_res.data();
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();
        vh.n_slots = xcache.slots();
        bind_scheduler(ver, drive.d.pcie_model);
#if defined(HERO_HAVE_DFLASH2)
        if (use_df2) ver.set_taps(df2.tap_layers());
#endif
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.spec, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        const bool use_mtp = !o.mtp.empty();
        if (use_mtp && !mtp.bind(wt, &native_head, ver.final_R_all(), err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
#if defined(HERO_HAVE_DFLASH2)
        if (use_df2 && !ver.tapping()) {
            std::fprintf(stderr, "hero generate: --draft dflash2: the verifier keeps no taps here; the MTP drafts instead\n");
            use_df2 = false;
        }
        if (use_df2 && !df2.bind(wt, &native_head, o.mtp_draft_vocab.empty() ? o.mtp + "/draft_vocab.bin" : o.mtp_draft_vocab, err)) {
            std::fprintf(stderr, "hero generate: --draft dflash2: %s. It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring "
                                 "0.25 GiB, a draft head 0.2 GiB); --vram-reserve-mib 1900 keeps it (the expert cache gives up about 2.5%% of its experts "
                                 "to the CPU). The MTP drafts instead.\n", err.c_str());
            use_df2 = false;
        }
        if (use_df2 && !df2.prepare(ver.tap_dev(), err)) {
            std::fprintf(stderr, "hero generate: --draft dflash2: %s. It needs about 1.2 GiB of VRAM in all (the pack 0.76 GiB, buffers and K/V ring "
                                 "0.25 GiB, a draft head 0.2 GiB); --vram-reserve-mib 1900 keeps it (the expert cache gives up about 2.5%% of its experts "
                                 "to the CPU). The MTP drafts instead.\n", err.c_str());
            use_df2 = false;
        }
        if (use_df2) std::fprintf(stderr, "hero generate: DFlash2 drafter on (%s, graphs captured in %.0f ms), the MTP layer stays as the fallback\n", o.draft_model.c_str(), df2.ms_capture);
#endif
        mem_mark("the verifier and the drafter's binding");
        ver.set_sampling(sp);
        if (use_mtp) mtp.set_draft_sampling(sp);
        ver.set_split(o.spec_split);

        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : 2);
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = fulcrum::share_units(o.pcie_frac);
        if (!attach_timeline()) return 1;
        const int64_t pcie0 = drive.d.pcie_experts;

        const int64_t files0 = src.file_reads(), ram0 = src.ram_reads();
        const uint64_t fbytes0 = src.file_blob_bytes(), fall0 = src.file_read_bytes();
        const double fms0 = src.file_ms();
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);

        const bool res_checking = std::getenv("HERO_ADAPT_CHECKRES") != nullptr && d_res != nullptr;
        std::vector<int32_t> res_back;
        int64_t res_windows = 0, res_bad = 0, res_bad_windows = 0;
        if (res_checking) {
            res_back.assign(host_res.size(), 0);
            drive.d.dres_check = res_back.data();
        }
        drive.d.evict_sync = d_res != nullptr && !drive.d.usage.empty() && (adapt_nowait() || adapt_lag() > 1) &&
                             adapt_evict_sync();

        constexpr size_t kResPatchCap = 16384;
        int32_t* res_pairs = drive.d.evict_sync ? res_pairs_alloc(kResPatchCap, {-1}) : nullptr;
        struct PreLaunchOff {
            hero::core::Verifier& v;
            hero::core::ExpertDispatch& d;
            int32_t* pairs;
            ~PreLaunchOff() {
                v.set_pre_launch(nullptr);
                d.dres_check = nullptr;
                if (pairs != nullptr) cudaFreeHost(pairs);
            }
        } pre_launch_off{ver, drive.d, res_pairs};
        if (drive.d.evict_sync || res_checking)
            ver.set_pre_launch([&](cudaStream_t cs, std::string& e) -> bool {
                if (drive.d.res_dirty) {
                    const int64_t n = res_patch_pairs(drive.d.res_dirty_idx, host_res, res_pairs, kResPatchCap);
                    cudaError_t r;
                    if (n >= 0) {
                        hero::kernels::res_patch(d_res, res_pairs, (int) n, cs);
                        r = cudaGetLastError();
                    } else {
                        r = res_put(d_res);
                    }
                    if (r != cudaSuccess) {
                        e = std::string("the residency table update failed: ") + cudaGetErrorString(r);
                        return false;
                    }
                    drive.d.res_dirty = false;
                    drive.d.res_dirty_idx.clear();
                }
                if (!res_checking) return true;
                cudaStreamSynchronize(cs);
                const int64_t bad = res_check(d_res, host_res, res_back, g.n_expert, res_windows);
                ++res_windows;
                res_bad += bad;
                res_bad_windows += bad > 0;
                return true;
            });
        int64_t swaps_total = 0;
        double ms_adapt = 0;
        cudaStream_t adapt_stream = nullptr;
        if (!drive.d.usage.empty() && cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: cannot create the refill stream\n");
            return 1;
        }

        std::vector<std::pair<int32_t, int32_t>> pending;
        int pending_age = 0;
        std::vector<void*> pin_live;
        cudaEvent_t adapt_ev = nullptr;
        cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);
        int64_t adapt_rounds = 0;
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;

            static const bool trace_pending = std::getenv("HERO_TRACE_ADAPT") != nullptr;
            if (wait) cudaEventSynchronize(adapt_ev);
            else if (cudaEventQuery(adapt_ev) != cudaSuccess) {
                if (trace_pending)
                    std::fprintf(stderr, "hero: PENDING not landed, %zu stay non-resident this window\n",
                                 pending.size());
                return;
            }
            if (trace_pending)
                std::fprintf(stderr, "hero: PENDING landed, %zu experts become resident\n", pending.size());
            unpin_blobs(pin_live);
            src.commit_exchanges();
            for (const auto& [i, slot] : pending) {
                host_res[(size_t) i] = slot;
                srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            }
            if (drive.d.evict_sync) {
                for (const auto& pr : pending) drive.d.res_dirty_idx.push_back(pr.first);
                drive.d.res_dirty = true;
            }
            pending.clear();
            pending_age = 0;
            if (d_res != nullptr && res_put(d_res) == cudaSuccess) {
                drive.d.res_dirty = false;
                drive.d.res_dirty_idx.clear();
            }
        };

        auto adapt = [&]() -> bool {
            const Clock::time_point ta = Clock::now();
            ++adapt_rounds;

            static const bool trace_adapt = std::getenv("HERO_TRACE_ADAPT") != nullptr;
            if (!pending.empty()) {
                if (trace_adapt)
                    std::fprintf(stderr, "hero: ADAPT round=%lld SKIPPED, %zu swaps still in flight\n",
                                 (long long) adapt_rounds, pending.size());
                return true;
            }
            if (trace_adapt) std::fprintf(stderr, "hero: ADAPT round=%lld considering\n", (long long) adapt_rounds);
            struct Swap { float gain; int32_t layer, in, out; };
            std::vector<Swap> swaps;
            std::vector<std::pair<float, int32_t>> cand, vict;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                cand.clear();
                vict.clear();
                const float* u = drive.d.usage.data() + l * g.n_expert;
                const int32_t* r = host_res.data() + l * g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    if (r[e] < 0) { if (u[e] >= 2.0f && !helper_holds(l, e)) cand.emplace_back(u[e], e); }
                    else vict.emplace_back(u[e], e);
                }
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + 1.5f) break;
                    swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }
            }
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);

            if (!resident_stage_swaps(src, host_res, g.n_expert, swaps,
                                      [&](int64_t) -> SwapHome { return {&xcache, adapt_stream, -1}; })) {
                std::fprintf(stderr, "hero generate: an adaptive refill failed (copying evicted experts back)\n");
                return false;
            }
            if (pin_blobs_on()) {
                std::vector<std::pair<uintptr_t, uintptr_t>> spans;
                for (const Swap& s : swaps)
                    if (const uint8_t* b = srcp->blob_stable(s.layer, s.in))
                        spans.emplace_back((uintptr_t) b,
                                           (uintptr_t) b + hero::kernels::cpu::expert_layout().blob_bytes(s.layer));
                pin_blobs(std::move(spans), pin_live);
            }

            const int dma_mode = hero::core::dma_batch_mode();
            std::vector<void*> cp_dst;
            std::vector<const void*> cp_src;
            std::vector<size_t> cp_bytes;
            for (const Swap& s : swaps) {
                const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                const int32_t slot = host_res[out];
                const uint8_t* b = srcp->blob_stable(s.layer, s.in);
                nib::guard_raw(s.layer, "the adaptive refill's copy in");
                const size_t blob_n = (size_t) hero::kernels::cpu::expert_layout().blob_bytes(s.layer);

                if (slot < 0 || b == nullptr) {
                    std::fprintf(stderr, "hero generate: an adaptive refill failed\n");
                    return false;
                }
                if (dma_mode != 0) {
                    cp_dst.push_back(xcache.device_slot(slot));
                    cp_src.push_back(b);
                    cp_bytes.push_back(blob_n);
                } else if (adapt_copy_h2d(xcache.device_slot(slot), b, blob_n, adapt_stream) != cudaSuccess) {
                    std::fprintf(stderr, "hero generate: an adaptive refill failed\n");
                    return false;
                }
                host_res[out] = hero::core::kNotResident;
                srcp->prefetch(s.layer, s.out);
                pending.emplace_back((int32_t) in, slot);
            }
            if (drive.d.evict_sync && !swaps.empty()) {
                for (const Swap& s : swaps) drive.d.res_dirty_idx.push_back((int32_t) (s.layer * g.n_expert + s.out));
                drive.d.res_dirty = true;
            }
            if (!cp_dst.empty() && hero::core::copy_blobs(cp_dst.data(), cp_src.data(), cp_bytes.data(), cp_dst.size(),
                                                            adapt_stream, dma_mode) != cudaSuccess) {
                std::fprintf(stderr, "hero generate: an adaptive refill failed\n");
                return false;
            }
            if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
            if (trace_adapt)
                std::fprintf(stderr, "hero: ADAPT round=%lld swapped %zu of %d slots, usage decayed\n",
                             (long long) adapt_rounds, swaps.size(), o.adapt_swaps);
            for (float& v : drive.d.usage) v *= o.adapt_decay;
            swaps_total += (int64_t) swaps.size();
            ms_adapt += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            return true;
        };
        int64_t p = spec_pos;
        int32_t x = (int32_t) tok;
        std::vector<int32_t> drafts((size_t) o.spec, 0);
        std::vector<float> dprob((size_t) o.spec, 1.0f);
        std::vector<int64_t> window_hist((size_t) o.spec + 1, 0);

        std::vector<int> t_cycle;
        if (const char* tc = std::getenv("HERO_SPEC_T_CYCLE"); tc != nullptr && tc[0] != '\0') {
            for (const char* q = tc; *q != '\0';) {
                const int v = std::atoi(q);
                if (v >= 1 && v <= o.spec) t_cycle.push_back(v);
                while (*q != '\0' && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        }

        const bool spec_cost = [] { const char* v = std::getenv("HERO_SPEC_COST"); return v != nullptr && v[0] == '1'; }();
        std::vector<float> dwin((size_t) o.spec, 0.0f);
        std::FILE* spec_trace = nullptr;
        if (const char* tf = std::getenv("HERO_SPEC_TRACE"); tf != nullptr && tf[0] != '\0') spec_trace = std::fopen(tf, "w");
        std::vector<double> t_cycle_ms((size_t) o.spec + 1, 0.0);
        std::vector<int64_t> t_cycle_n((size_t) o.spec + 1, 0), t_cycle_seen((size_t) o.spec + 1, 0);

        bool first_window = native_pack;
        const int S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
#if defined(HERO_HAVE_DFLASH2)
        const bool spec_uses_df2 = use_df2;
#else
        const bool spec_uses_df2 = false;
#endif
        const bool gated_proposal = use_mtp && mtp.prob() && hero::core::spec_gate_pick() &&
            gated_proposal_usable(o.pipeline_windows < 2 && o.batch == 0 && !multi_gpu && drive.d.remote_count == 0,
                                  o.lookup_chain, o.adapt_swaps, o.pcie_frac != 0.0 || o.pcie_frac_auto,
                                  spec_cost || spec_uses_df2 || !t_cycle.empty() || o.spec_corrupt > 0, o.spec, o.spec_min_p);
        if (gated_proposal && !follow.empty())
            std::fprintf(stderr, "hero generate: --spec-follow replaces outputs before acceptance (teacher-forced diagnostic, not sampling-law evidence)\n");
        hero::core::MtpDrafter::DraftResult generation;
        hero::core::gated::Packet proposal;
        {
            const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p, o.max_context);
            if (use_mtp && !first_window &&
                !mtp.draft_first(o.spec, ss.R, x, p - 1, drafts.data(), err, dprob.data(), (float) o.spec_min_p,
                                 nullptr, gated_proposal ? &generation : nullptr)) {
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
        }
        std::vector<int32_t> window((size_t) o.spec), outv((size_t) o.spec);
        std::vector<uint8_t> fdiff((size_t) o.spec, 0);
        std::FILE* hashes = o.window_hashes.empty() ? nullptr : std::fopen(o.window_hashes.c_str(), "w");
        if (!o.window_hashes.empty() && hashes == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.window_hashes.c_str());
            return 1;
        }
        std::vector<float> hash_rows;
        std::vector<int64_t> accepted_hist((size_t) o.spec, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0, corrupt_counter = 0;
        if (use_mtp && S_mtp < o.spec) mtp.set_max_drafts(S_mtp - 1);
        hero::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        hero::spec::DraftPolicy policy(o.spec);
        auto source_policy = policy;
        hero::spec::DraftPolicy::ChainState chain_st;
        int chain_rows = 1;
        if (const char* tab = std::getenv("HERO_SPEC_COST_TABLE"); spec_cost && tab != nullptr && tab[0] != '\0') {

            double ms[hero::spec::DraftPolicy::kMaxT] = {};
            int n = 0, bucket = 0;
            for (const char* q = tab; *q != '\0' && bucket < hero::spec::DraftPolicy::kCtxBuckets;) {
                if (n < hero::spec::DraftPolicy::kMaxT) ms[n++] = std::atof(q);
                while (*q != '\0' && *q != ',' && *q != ';') ++q;
                const bool end_list = *q == ';' || *q == '\0';
                if (*q != '\0') ++q;
                if (end_list) {
                    policy.seed_costs(ms, n, 6.0, bucket++);
                    n = 0;
                }
            }
        }
        policy.set_robust(spec_cost);
        if (spec_cost && use_mtp)
            mtp.set_chain_rule([&](int idx, float pj) {
                const bool k = policy.keep_draft(chain_st, idx, pj, S_mtp);
                chain_rows = chain_st.best_rows;
                return k;
            });
        std::vector<int32_t> sbuf((size_t) o.spec, 0);
        int64_t sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
        int64_t chain_windows = 0, chain_drafts = 0, chain_ok = 0;
        std::vector<int32_t> cbuf((size_t) o.spec, 0), ctail;
        hero::spec::PromptLookupSource lookup_src(sfx);
        const bool sfx_on = o.suffix_draft > 0 || o.lookup_chain > 0;
        if (sfx_on) {
            for (int64_t t : o.tokens) sfx.append((int32_t) t);
            for (int64_t t : produced) sfx.append((int32_t) t);
        }
        if (o.lookup_chain > 0) {
            extra_sources_reset();
            for (int64_t t : o.tokens) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }
            for (int64_t t : produced) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }
        }
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;

        if (const char* sw = std::getenv("HERO_SPEC_WATCH"); sw != nullptr && std::atoi(sw) > 0) {
            const int limit = std::atoi(sw);
            hero::core::progress().busy.store(true);
            std::thread([limit] {
                hero::core::Progress& pr = hero::core::progress();
                uint64_t last = pr.beats.load(), ticks_at = pr.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = pr.beats.load();
                    if (b != last) { last = b; ticks_at = pr.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    std::fprintf(stderr, "hero generate: no progress for %d s (%s)\n", limit, stage_text().c_str());
                    stall_report(stderr, pr.ticks.load() - ticks_at);
                    hero::core::release_gpu_waits(stderr);
                    std::fflush(stderr);
                    std::abort();
                }
            }).detach();
        }

        auto draft_next = [&](int T_, int a_) -> bool {
#if defined(HERO_HAVE_DFLASH2)
            if (use_df2) {
                static const bool wait_commit_first = std::getenv("HERO_DF2_WAITCOMMIT") != nullptr;
                if (wait_commit_first && !ver.wait_commit(err)) return false;
                int32_t dd[hero::core::Dflash2Drafter::kDrafts];
                float pp[hero::core::Dflash2Drafter::kDrafts];
                if (!df2.draft(ver.tap_dev(), a_ + 1, p, outv[(size_t) a_], dd, pp, err)) return false;
                for (size_t i = 0; i < drafts.size() && i < (size_t) hero::core::Dflash2Drafter::kDrafts; ++i) { drafts[i] = dd[i]; dprob[i] = pp[i]; }

                if (ss.ple.ready() && ss.ple.table != nullptr) {
                    int n_pf = 0;
                    const int cap = std::min<int>(S_mtp, (int) drafts.size() + 1);
                    double chain = 1.0;
                    for (int t = 1; t < cap; ++t) {
                        if (o.draft_conf > 0.0) { if ((chain *= (double) dprob[(size_t) t - 1]) < o.draft_conf) break; }
                        else if (o.spec_min_p > 0.0 && dprob[(size_t) t - 1] < (float) o.spec_min_p) break;
                        ++n_pf;
                    }
                    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                    auto pf = [&](int32_t tok) {
                        uint32_t rows16[hero::kernels::PLE_N_HEADS];
                        hero::kernels::ngram_rows(&tok, prev, 1, ss.ple.consts, rows16);
                        prev[0] = prev[1];
                        prev[1] = tok;
                        ss.ple.table->prefetch_rows(rows16);
                    };
                    pf(outv[(size_t) a_]);
                    for (int i = 0; i < n_pf; ++i) pf(drafts[(size_t) i]);
                }
                return true;
            }
#endif
            return mtp.draft(T_, outv.data(), p, a_, drafts.data(), err, dprob.data(), (float) o.spec_min_p,
                             nullptr, gated_proposal ? &generation : nullptr);
        };
        int win_cap = timeline.lfu ? 1 : o.spec;
        while ((int64_t) produced.size() < max_new) {
            const Clock::time_point t0 = Clock::now();
        retry_round:
            hero::core::progress_at("spec loop: choosing the window", (int64_t) produced.size());
            int T = S_mtp;
            policy.set_context(p);
            bool from_sfx = false;
            int sfx_match = 0;
            if (gated_proposal) {
                source_policy.apply_costs(p);
                if (!prepare_gated_window(proposal, generation, sfx, source_policy, o.suffix_draft > 0, first_window,
                                          (int) std::min<int64_t>(win_cap, o.max_context - p), S_mtp, (int) ver.vocab(),
                                          (float) o.spec_min_p, mtp.spec_q(), drafts.data(), dprob.data(), sbuf.data(),
                                          sfx_match, err)) {
                    std::fprintf(stderr, "hero generate: %s\n", err.c_str()); return 1;
                }
                T = proposal.T; from_sfx = proposal.from_sfx;
                std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) o.spec, dwin.begin());
            } else {
            if (use_mtp && spec_cost && !first_window) {
                T = std::clamp(chain_rows, 1, S_mtp);
            } else if (use_mtp && o.spec_min_p > 0.0) {
                T = 1;
                while (T < S_mtp && dprob[(size_t) T - 1] >= (float) o.spec_min_p) ++T;
            }
#if defined(HERO_HAVE_DFLASH2)
            if (use_df2 && o.draft_conf > 0.0) {
                T = 1;
                double chain = 1.0;
                while (T < S_mtp && (chain *= (double) dprob[(size_t) T - 1]) >= o.draft_conf) ++T;
            }
#endif
            if (first_window) T = 1;
            std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) o.spec, dwin.begin());
            if (!t_cycle.empty() && !first_window) T = t_cycle[(size_t) (rounds % (int64_t) t_cycle.size())];
            if (o.suffix_draft > 0 && !first_window) {
                const int k = sfx.propose(o.spec - 1, sbuf.data());
                sfx_match = sfx.last_match();

                const bool probabilistic = use_mtp && mtp.prob();
                if (k > 0 && (probabilistic || !use_mtp || sbuf[0] == drafts[0])) {
                    const hero::spec::DraftPolicy::Pick pk = probabilistic
                        ? source_policy.choose(S_mtp, k, sfx_match) : policy.choose(T, k, sfx_match);
                    if (pk.lookup) { T = pk.t; from_sfx = true; }
                }
            }
            }

            const int room = (int) std::min<int64_t>(win_cap, o.max_context - p);
            T = std::min(T, room);

            int chain_n = 0, cm = 0;
            if (o.lookup_chain > 0 && use_mtp && !first_window && !from_sfx && T < room) {
                int csrc = -1;
                const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);
                chain_n = hero::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                             std::min(o.lookup_chain, room - T), o.lookup_chain_min,
                                                             cbuf.data(), &cm, &csrc);
                if (chain_n > 0 && std::getenv("HERO_LOOKUP_CHAIN_FIXED") == nullptr) {
                    double p_mtp = 1.0;
                    for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                    chain_n = policy.chain(T, p_mtp, chain_n, cm);
                }
            }
            const int T_mtp = T;
            T += chain_n;
            const bool timed_round = !first_window;
            ++window_hist[(size_t) T];
            if (p + T > o.max_context) {
                std::fprintf(stderr, "hero generate: ran out of context at position %lld\n", (long long) p);
                return 2;
            }
            window[0] = x;
            for (int i = 1; i < T; ++i) {
                const size_t at = produced.size() - 1 + (size_t) i;
                int32_t d = from_sfx ? sbuf[(size_t) i - 1] : use_mtp ? drafts[(size_t) i - 1]
                                                    : at < oracle.size() ? (int32_t) oracle[at] : 0;
                if (i >= T_mtp) d = cbuf[(size_t) (i - T_mtp)];
                if (o.spec_corrupt > 0 && (++corrupt_counter % o.spec_corrupt) == 0) d = (d + 1) % (int32_t) n_vocab;
                window[(size_t) i] = d;
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;

            if (adapt_nowait()) apply_pending(false);
                else if (pending.empty() || ++pending_age >= adapt_lag()) apply_pending(true);
            if (gated_proposal) ver.set_spec_proposal(proposal.n_q ? proposal.mu.data() : nullptr, proposal.n_q);
            else if (use_mtp && mtp.prob() && !from_sfx && T_mtp > 1 && o.spec_corrupt <= 0) ver.set_spec_q(mtp.spec_q(), T_mtp - 1);
            const auto decode_pool_fn = use_mtp && mtp.prob() ? &drive_pool_multi_invariant : &drive_pool_multi;
            if (!ver.run(T, window.data(), p, decode_pool_fn, &drive, outv.data(), err)) {

                if (T > 2 && !first_window && !gated_proposal && err.find("out of memory") != std::string::npos) {
                    win_cap = T - 1;
                    --window_hist[(size_t) T];
                    std::fprintf(stderr, "hero generate: not enough VRAM left for a %d-token verify window: windows are %d tokens at most from here\n", T, win_cap);
                    err.clear();
                    goto retry_round;
                }
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
            if (drive.d.failed) {
                std::fprintf(stderr, "hero generate: the expert pool failed at layer %lld expert %lld: %s\n",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            if (hashes != nullptr) {
                const size_t n_floats = (size_t) T * (size_t) (g.hc * g.n_embd);
                hash_rows.resize(n_floats);
                cudaMemcpy(hash_rows.data(), ver.final_R_all(), n_floats * sizeof(float), cudaMemcpyDeviceToHost);
                uint64_t h = 1469598103934665603ull;
                const auto* bytes = (const uint8_t*) hash_rows.data();
                for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
                std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) p, T, (unsigned long long) h);
                for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) outv[(size_t) i]);
                std::fprintf(hashes, "\n");
            }
            if (!follow.empty()) {
                const size_t k0 = produced.size();
                for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                    fdiff[(size_t) i] = outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                    outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
                }
            }
            const int accepted = fulcrum::accepted_drafts({window.data(), size_t(T)}, outv);
            const bool initial_round = first_window;
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();

                if (const char* fl = std::getenv("HERO_DUMP_FIRST_LOGITS")) {
                    std::vector<float> row((size_t) ver.vocab());
                    std::FILE* f = ver.copy_logits(0, row.data()) ? std::fopen(fl, "wb") : nullptr;
                    if (f == nullptr || std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size())
                        std::fprintf(stderr, "hero generate: HERO_DUMP_FIRST_LOGITS: cannot write %s\n", fl);
                    if (f) std::fclose(f);
                }
            }

            std::thread adapt_thr;
            bool adapt_ok = true;
            if (!drive.d.usage.empty() && ((rounds + 1) % o.adapt_iv(rounds)) == 0)
                adapt_thr = std::thread([&] { hero::platform::name_this_thread("hero-adapt"); hero::aux_cpus::pin_current_thread(); adapt_ok = adapt(); });
            hero::core::progress_at("spec loop: commit", (int64_t) T);
            const auto outputs = fulcrum::select_output({outv.data(), size_t(accepted + 1)},
                                                        max_new - int64_t(produced.size()), stop_tokens);
            if (!ver.commit(outputs.count, err)) {
                if (adapt_thr.joinable()) adapt_thr.join();
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
            const int a = outputs.count - 1;
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
            if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
            if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }
            const bool eos = outputs.stopped;
            for (int i = 0; i < outputs.count; ++i) {
                produced.push_back(outv[(size_t) i]);
                if (sfx_on) sfx.append(outv[(size_t) i]);
                if (o.lookup_chain > 0) extra_sources_append(&outv[(size_t) i], 1);
                if (!follow.empty()) { follow_differ += fdiff[(size_t) i]; ++follow_emitted; }
            }
            if (eos) {
                if (adapt_thr.joinable()) adapt_thr.join();
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            generation = {};
            const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p + a + 1, o.max_context);
            const bool drafted = !use_mtp || (int64_t) produced.size() >= max_new || draft_next(T, a);
            if (adapt_thr.joinable()) adapt_thr.join();
            if (!adapt_ok) return 1;
            if (!drafted) {
                std::fprintf(stderr, "hero generate: %s\n", err.c_str());
                return 1;
            }
            x = produced.back();
            p += outputs.count;
            const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            total_ms += round_ms;
            if (gated_proposal && !initial_round) source_policy.observe_committed(from_sfx, from_sfx ? T : std::min(S_mtp, room), a, sfx_match);
            if (gated_proposal && !initial_round && timed_round)
                source_policy.defer_cost(std::max<int64_t>(p - a - 2 + T, p + S_mtp), T, round_ms);
            if (spec_trace != nullptr && timed_round) {
                std::fprintf(spec_trace, "%d %d %d %.3f", T, a, from_sfx ? 1 : 0, round_ms);
                for (int i = 0; i < o.spec - 1; ++i) std::fprintf(spec_trace, " %.4f", (double) dwin[(size_t) i]);
                std::fprintf(spec_trace, "\n");
            }
            if (!t_cycle.empty() && timed_round && T <= o.spec && t_cycle_seen[(size_t) T]++ > 0) {
                t_cycle_ms[(size_t) T] += round_ms;
                ++t_cycle_n[(size_t) T];
            }
            if (spec_cost && use_mtp && timed_round && !from_sfx) policy.observe_probs(dwin.data(), T_mtp - 1, a);
            if (timed_round && chain_n == 0) policy.observe(from_sfx, T, a, sfx_match, round_ms);
            else if (timed_round) policy.observe_chain(T_mtp, chain_n, a, cm, round_ms);
            if (rounds % 64 == 0)
                std::fprintf(stderr, "hero generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }

        if (!ver.wait_commit(err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        if (hashes != nullptr) std::fclose(hashes);
        if (spec_trace != nullptr) std::fclose(spec_trace);
        std::printf("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n",
                    "speculation", (long long) rounds, o.spec, (long long) drafts_ok, (long long) drafts_total,
                    drafts_total > 0 ? (double) drafts_ok / (double) drafts_total : 0.0,
                    rounds > 0 ? (double) (drafts_ok + rounds) / (double) rounds : 0.0);
        if (!follow.empty())
            std::printf("%-24s %lld of %lld emitted tokens differ from the argmax\n", "follow",
                        (long long) follow_differ, (long long) follow_emitted);
        if (o.spec_min_p > 0.0) {
            std::printf("%-24s", "window sizes");
            for (size_t i = 1; i < window_hist.size(); ++i) std::printf(" T%zu:%lld", i, (long long) window_hist[i]);
            std::printf("  (min draft probability %.2f)\n", o.spec_min_p);
        }
        if (o.suffix_draft > 0)
            std::printf("%-24s %lld windows, drafts accepted %lld of %lld\n", "suffix drafts", (long long) sfx_windows,
                        (long long) sfx_ok, (long long) sfx_drafts);
        if (o.lookup_chain > 0)
            std::printf("%-24s %lld windows, chained drafts accepted %lld of %lld\n", "lookup chain",
                        (long long) chain_windows, (long long) chain_ok, (long long) chain_drafts);
        if (spec_cost) std::printf("%-24s %s\n", "spec cost table", policy.cost_table_text().c_str());
        if (!t_cycle.empty()) {
            std::printf("%-24s", "window cost (ms/round)");
            for (size_t i = 1; i < t_cycle_ms.size(); ++i)
                if (t_cycle_n[i] > 0) std::printf(" T%zu:%.2f(n=%lld)", i, t_cycle_ms[i] / (double) t_cycle_n[i], (long long) t_cycle_n[i]);
            std::printf("\n");
            {
                const std::string pt = ver.profile_by_t_report();
                if (!pt.empty()) std::printf("GPU stages per window width (ms):\n%s", pt.c_str());
                const std::string rs = ver.route_stats_report();
                if (!rs.empty()) std::printf("routed experts per window width:\n%s", rs.c_str());
            }
        }
        std::printf("%-24s", "accepted per round");
        for (size_t i = 0; i < accepted_hist.size(); ++i) std::printf(" %zu:%lld", i, (long long) accepted_hist[i]);
        std::printf("\n");
        if (rounds > 0)
            std::printf("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                        "distinct / %.2f routed per layer\n",
                        "verify window", ver.ms_wait / rounds, ver.ms_pool / rounds, ver.ms_host / rounds,
                        ver.ms_commit / rounds,
                        (double) (drive.d.multi_misses - misses0) / (double) (rounds * g.n_layers),
                        (double) (drive.d.multi_entries - entries0) / (double) (rounds * g.n_layers));
        if (rounds > 0)
            std::printf("%-24s gate/up %.3f  quantize %.3f  down %.3f ms/round; %.1f GB/s over the rows phases; "
                        "CPU pool call %.3f ms/round", "pool multi", pool.ms_multi_gu / rounds,
                        pool.ms_multi_q / rounds, pool.ms_multi_down / rounds,
                        (double) pool.multi_bytes / 1e6 / std::max(1e-9, pool.ms_multi_gu + pool.ms_multi_down),
                        (drive.cpu_ms - pool_ms0) / rounds);
        if (rounds > 0 && pool.numa_slices() == 2)
            std::printf("; numa slices: s0 %.3f ms  s1 %.3f ms", pool.numa_slice_ms(0) / rounds, pool.numa_slice_ms(1) / rounds);
        if (rounds > 0) std::printf("\n");
        if (rounds > 0)
            std::printf("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                        drive.d.ms_plan / rounds, drive.d.ms_actq / rounds, drive.d.ms_jobs / rounds,
                        drive.d.ms_run / rounds);
        if (rounds > 0 && !drive.d.usage.empty())
            std::printf("%-24s %lld experts swapped into the VRAM tier (every %d rounds, %.3f ms/round)\n", "adaptive tier",
                        (long long) swaps_total, o.adapt_every, ms_adapt / rounds);
        if (res_checking)
            std::printf("%-24s %lld windows, %lld with mismatches (%lld entries), %lld layer-windows with CPU experts and "
                        "no activation published\n", "residency check", (long long) res_windows,
                        (long long) res_bad_windows, (long long) res_bad, (long long) drive.d.stale_x);
        if (src.complement_ready())
            std::printf("%-24s %.2f GiB of experts in RAM, %lld exchanged with the VRAM tier, %lld blob reads from "
                        "the file\n", "resident RAM", (double) src.resident_bytes() / 1073741824.0,
                        (long long) src.exchanges(), (long long) src.file_reads());
        if (srcp == &src) {
            const double fms = src.file_ms() - fms0, fmb = (double) (src.file_blob_bytes() - fbytes0) / 1e6;
            std::printf("%-24s decode: RAM %lld blobs, files %lld blobs, %.1f MB read from the files (%.2f MB/round, "
                        "%.1f ms/round of reading, %.2f GB/s per reading thread)%s; prompt copies %.1f MB\n",
                        "expert tiers", (long long) (src.ram_reads() - ram0), (long long) (src.file_reads() - files0),
                        fmb, rounds > 0 ? fmb / rounds : 0.0, rounds > 0 ? fms / rounds : 0.0,
                        fms > 0 ? fmb / fms : 0.0, src.gguf_mode() ? " (the GGUF in place)" : "",
                        (double) (fall0 - fbytes0) / 1e6);
            if (src.io_stats()) {
                const hero::core::FileExpertSource::IoCounters ic = src.io_counters();
                std::printf("%-24s file reads: page cache held %.1f MB, not %.1f MB (mincore at the read); io prefetch %s: "
                            "%llu read ahead, %llu used, %llu unused, %llu skipped (cached), %llu dropped; pread %.1f MB in %llu calls "
                            "(%.2f ms each); decode waited %.1f ms/round in the fetches\n", "io path",
                            (double) ic.cached_bytes / 1e6, (double) ic.uncached_bytes / 1e6, src.io_prefetch() ? "on" : "off",
                            (unsigned long long) ic.pf_read_blobs, (unsigned long long) ic.pf_used,
                            (unsigned long long) ic.pf_unused, (unsigned long long) ic.pf_resident_skips,
                            (unsigned long long) ic.pf_dropped, (double) ic.pread_bytes / 1e6,
                            (unsigned long long) ic.pread_n, ic.pread_n > 0 ? (double) ic.pread_us / 1e3 / (double) ic.pread_n : 0.0,
                            rounds > 0 ? (double) ic.crit_us / 1e3 / rounds : 0.0);
            }
            if (drive.d.lookahead != nullptr)
                std::printf("%-24s %lld experts warmed, %lld of the file tier's %lld blob reads had been warmed (%.1f%%); "
                            "predictor %.1f ms/round on its thread, %lld layers skipped (still busy)\n", "routing prefetch",
                            (long long) src.warmed(), (long long) src.warmed_hits(),
                            (long long) (src.file_reads() - files0),
                            src.file_reads() > files0 ? 100.0 * (double) src.warmed_hits() / (double) (src.file_reads() - files0) : 0.0,
                            rounds > 0 ? drive.d.lookahead->busy_ms() / rounds : 0.0, (long long) drive.d.lookahead->skipped());
        }
        if (rounds > 0 && drive.d.timeline)
            std::printf("%-24s %.2f distinct experts per layer transferred by Algorithm 1\n",
                        "Fulcrum", (double) (drive.d.pcie_experts - pcie0) / (double) (rounds * g.n_layers));
        if (rounds > 0 && drive.d.pcie_num > 0)
            std::printf("%-24s %.2f distinct experts per layer read over PCIe (share %d/256 of the misses)\n",
                        "pcie experts", (double) (drive.d.pcie_experts - pcie0) / (double) (rounds * g.n_layers),
                        drive.d.pcie_num);
        if (rounds > 0 && ver.pcie_balance_on()) {
            const hero::core::PcieModel& pm = drive.d.pcie_model;
            if (pm.hero)
                std::printf("%-24s CPU %.0f us + %.0f an expert (t_cpu)%s, GPU %.0f us + %.0f a hit (t_gpu) + %.0f a PCIe "
                            "expert (t_pctr + t_gpu) (the HERO split per layer from these)\n", "hero model", 1000 * pm.a,
                            1000 * pm.c, pm.hero_contention ? " + DRAM term" : "", 1000 * pm.g0, 1000 * pm.gv, 1000 * pm.g);
            else
                std::printf("%-24s CPU %.0f us + %.0f an expert + %.0f a PCIe one, GPU %.0f us + %.0f a PCIe expert (the "
                            "PCIe count per layer from these)\n", "pcie model", 1000 * pm.a, 1000 * pm.c, 1000 * pm.d,
                            1000 * pm.g0, 1000 * pm.g);
        }
        (void) pool_ms0;
#if defined(HERO_HAVE_DFLASH2)
        if (use_df2 && df2.rounds > 0)
            std::printf("%-24s %.3f ms/round drafting (%lld rounds, GPU %.3f), %.0f MiB of VRAM\n", "dflash2", df2.ms_draft / (double) df2.rounds,
                        (long long) df2.rounds, df2.ms_gpu / (double) df2.rounds, (double) df2.vram_bytes() / 1048576.0);
        else
#endif
        if (use_mtp && rounds > 0)
            std::printf("%-24s %.3f ms/round drafting (%lld rounds), MTP prompt %.1f ms, %.0f MiB of VRAM\n", "mtp",
                        mtp.ms_draft / (double) mtp.rounds, (long long) mtp.rounds, mtp.ms_prefill,
                        (double) mtp.vram_bytes() / 1048576.0);
    }

    if (dump != nullptr && std::fclose(dump) != 0) {
        std::fprintf(stderr, "hero generate: cannot finish logits dump\n");
        return 1;
    }
    if (layer_dump != nullptr) {
        std::fclose(layer_dump);
        cudaFreeHost(layer_stage);
        std::printf("%-24s %s (%lld layers + the input x %d streams x %lld per position)\n", "layers dumped",
                    o.dump_layers.c_str(), (long long) g.n_layers, (int) g.hc, (long long) g.n_embd);
    }
    if (half_dump != nullptr) {
        std::fclose(half_dump);
        cudaFreeHost(half_stage);
        std::printf("%-24s %s (%lld layers x %llu per position)\n", "halves dumped", o.dump_halves.c_str(),
                    (long long) g.n_layers, (unsigned long long) half_stride);
    }
    if (routing != nullptr) {
        std::fclose(routing);
        drive.routing = nullptr;
        std::printf("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped",
                    o.dump_routing.c_str(), (long long) drive.calls);
    }
    if (o.stage_timing) hero::core::stage_timing_report(g.n_layers);

    const int64_t decoded = (int64_t) produced.size();
    std::printf("prompt  :");
    for (int64_t t : o.tokens) std::printf(" %lld", (long long) t);
    std::printf("\noutput  :");
    for (int64_t t : produced) std::printf(" %lld", (long long) t);
    std::printf("\n");
    const double decode_ms = decoded > 0 ? total_ms / (double) decoded : 0.0;
    std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1)
        std::printf("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), prefill_ms,
                    prefill_ms > 0 ? 1000.0 * (double) (n_prompt - 1) / prefill_ms : 0.0, ttft_ms);
    if (!o.dump_mixed.empty()) {
        std::vector<float> mx((size_t) g.n_embd);
        if (cudaMemcpy(mx.data(), ss.block.mixed, mx.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
            std::fprintf(stderr, "hero generate: reading mixed back failed\n");
            return 1;
        }
        std::FILE* mf = std::fopen(o.dump_mixed.c_str(), "wb");
        if (mf == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.dump_mixed.c_str());
            return 1;
        }
        std::fwrite(mx.data(), sizeof(float), mx.size(), mf);
        std::fclose(mf);
        double s2 = 0, mag = 0;
        for (float v : mx) { s2 += (double) v * (double) v; mag += std::fabs((double) v); }
        std::printf("%-24s %s (n_embd %lld, rms %.5g, mean|.| %.5g)\n", "mixed dumped", o.dump_mixed.c_str(),
                    (long long) g.n_embd, std::sqrt(s2 / (double) mx.size()), mag / (double) mx.size());
    }

    if (!o.dump_residual.empty()) {
        std::vector<float> R((size_t) g.hc * g.n_embd);
        if (cudaMemcpy(R.data(), ss.R, R.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: reading R back failed\n");
            return 1;
        }
        std::FILE* rf = std::fopen(o.dump_residual.c_str(), "wb");
        if (rf == nullptr) {
            std::fprintf(stderr, "hero generate: cannot write %s\n", o.dump_residual.c_str());
            return 1;
        }
        const int32_t hdr[2] = {(int32_t) g.hc, (int32_t) g.n_embd};
        std::fwrite(hdr, sizeof hdr, 1, rf);
        std::fwrite(R.data(), sizeof(float), R.size(), rf);
        std::fclose(rf);
        double mag = 0, mx = 0;
        int bad = 0;
        for (float v : R) {
            if (!std::isfinite(v)) ++bad;
            else { mag += std::fabs((double) v); mx = std::max(mx, (double) std::fabs((double) v)); }
        }
        std::printf("%-24s %s (%d x %lld, nonfinite %d, mean|.| %.4g, max|.| %.4g)\n", "residual dumped",
                    o.dump_residual.c_str(), (int) g.hc, (long long) g.n_embd, bad, mag / (double) R.size(), mx);
    }

    if (o.stats) {
        std::printf("%-24s %.3f ms/token (WALL CLOCK: embed, layers, head, sample)\n", "  per token", decode_ms);

        if (phase_tokens > 0) {
            const double pt = (double) phase_tokens;
            std::printf("%-24s PLE %.3f  embed %.3f  LAYERS %.3f  head %.3f  readback %.3f  sample %.3f  "
                        "(sum %.3f of %.3f ms)\n",
                        "  token host phases", ms_ple / pt, ms_embed / pt, ms_layers / pt, ms_head / pt,
                        ms_readback / pt, ms_sample / pt,
                        (ms_ple + ms_embed + ms_layers + ms_head + ms_readback + ms_sample) / pt, decode_ms);
        }
        if (const std::string io = ple_table.io_report(); !io.empty()) std::printf("  %s\n", io.c_str());

        const double pool_positions = g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0;
        std::printf("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n",
                    "  the CPU expert pool", pool_positions > 0.0 ? drive.cpu_ms / pool_positions : 0.0,
                    (long long) g.n_layers, pool_positions, (long long) drive.calls);

        if (pool_positions > 0.0) {
            double wp = 0, dr = 0, rp = 0;
            pool.phase_ms(wp, dr, rp);
            const double per = pool_positions;
            std::printf("%-24s   wait-park %.3f  drain %.3f  re-park %.3f  ms/token\n",
                        "  pool phases", wp / per, dr / per, rp / per);
        }
        std::printf("%-24s %lld blobs read\n", "  expert blobs", (long long) srcp->reads());
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
            std::printf("  CUDA%d experts           %lld routed entries computed\n",
                        r + 1, (long long) remote_experts[(size_t) r].computed());

        if (o.expert_cache > 0) {
            const int64_t look = drive.d.cache_hits + drive.d.cache_admitted + drive.d.cache_refused;
            const int64_t hl = drive.d.hit_ready + drive.d.hit_late;
            std::printf("%-24s %lld of %lld layers the hit work was DONE when the pool returned\n",
                        "  R4 overlap", (long long) drive.d.hit_ready, (long long) hl);
            std::printf("%-24s %lld of %lld = %.4f      (%lld admitted, %lld refused, cache %.4f%% full)\n",
                        "  R4 expert-cache hits", (long long) drive.d.cache_hits, (long long) look,
                        look > 0 ? (double) drive.d.cache_hits / (double) look : 0.0,
                        (long long) drive.d.cache_admitted, (long long) drive.d.cache_refused,
                        100.0 * (double) (drive.d.cache_admitted + drive.d.cache_hits > 0
                                              ? (double) xcache.resident() / (double) xcache.slots()
                                              : 0.0));
        }
        if (kvg.on)
            std::printf("%-24s %lld cells in VRAM, %lld grows, %lld trims, %lld experts given up, %lld refilled\n",
                        "  elastic K/V", (long long) kvg.cells, (long long) kvg.grows, (long long) kvg.trims,
                        (long long) kvg.evicted, (long long) kvg.refilled);
        if (tgraph.captured && tgraph.calls > 0) {
            const double per = (double) tgraph.calls;
            std::printf("%-24s wait for rings %.3f  pool %.3f ms/token  (%lld flushes over %lld positions)\n",
                        "  token graph", tgraph.ms_wait / per, tgraph.ms_pool / per, (long long) tgraph.flushes,
                        (long long) tgraph.calls);
        }
        if (gr.captured && gr.calls_total > 0) {

            const int64_t positions = gr.calls_total;
            std::printf("%-24s %lld of %lld over %lld positions\n", "  rings seen MID-GRAPH",
                        (long long) gr.rings_mid_graph, (long long) (g.n_layers * positions),
                        (long long) positions);
            std::printf("%-24s %.3f ms of a %.3f ms layer\n", "  ring latency",
                        gr.ms_to_ring / (double) (g.n_layers * positions), decode_ms / (double) g.n_layers);

            const double perlap = (double) (g.n_layers * positions);
            std::printf("%-24s %.3f ms/token over %.0f positions (%.3f ms/layer, after the ring)\n",
                        "  host after ring", pool_positions > 0.0 ? gr.ms_host / pool_positions : 0.0,
                        pool_positions, gr.ms_host / perlap);
        }
    }

    if (dump != nullptr) std::printf("%-24s %s\n", "logits dumped", o.dump_logits.c_str());

    hero::core::session_graphs_free(gr);
    hero::core::doorbell_free(db);
    cudaFree(d_next);
    cudaFree(d_logits);
    cudaFree(d_emb);
    cudaFree(d_parts);
    cudaFree(sbuf);
    cudaFree(arena);
    return 0;
}
