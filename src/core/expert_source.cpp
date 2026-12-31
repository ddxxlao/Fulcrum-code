#include "hero/core/expert_source.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include "hero/artifact/gguf_reader.hpp"
#include "hero/platform/memory.hpp"
#include "hero/platform/thread_name.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hero::core {

namespace {

void close_direct(void* h) {
#if defined(_WIN32)
    CloseHandle((HANDLE) h);
#else
    ::close((int) (intptr_t) h);
#endif
}

#if defined(__linux__)

struct TierProbeResult { bool done = false, ok = false; double direct_bps = 0, cached_bps = 0; };

bool file_tier_probe(const std::vector<std::string>& paths, double& direct_bps, double& cached_bps) {
    static std::mutex mu;
    static TierProbeResult memo;
    std::lock_guard<std::mutex> lk(mu);
    if (memo.done) { direct_bps = memo.direct_bps; cached_bps = memo.cached_bps; return memo.ok; }
    memo.done = true;
    const std::string* best = nullptr;
    uint64_t size = 0;
    for (const std::string& p : paths) {
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0 && (uint64_t) st.st_size > size) { size = (uint64_t) st.st_size; best = &p; }
    }
    constexpr uint64_t kRegion = 1ull << 20;
    constexpr int kPerPass = 96, kRounds = 2;
    constexpr int kDirectThreads = 8, kCachedThreads = 3;
    if (best == nullptr || size < 8ull * kPerPass * kRegion * 2) return false;
    const int fd_d = ::open(best->c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    const int fd_b = ::open(best->c_str(), O_RDONLY | O_CLOEXEC);
    void* map = fd_b >= 0 ? mmap(nullptr, (size_t) size, PROT_READ, MAP_SHARED, fd_b, 0) : MAP_FAILED;
    auto cleanup = [&] {
        if (map != MAP_FAILED) munmap(map, (size_t) size);
        if (fd_d >= 0) ::close(fd_d);
        if (fd_b >= 0) ::close(fd_b);
    };
    if (fd_d < 0 || map == MAP_FAILED) { cleanup(); return false; }
    const uint8_t* base = static_cast<const uint8_t*>(map);
    uint64_t seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 6364136223846793005ull + 1442695040888963407ull;
    std::vector<uint64_t> used;
    auto pick = [&](std::vector<uint64_t>& out) {
        out.clear();
        std::vector<unsigned char> vec(kRegion / 4096);
        for (int tries = 0; (int) out.size() < kPerPass && tries < kPerPass * 40; ++tries) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t off = ((seed >> 20) % (size / kRegion)) * kRegion;
            if (std::find(used.begin(), used.end(), off) != used.end()) continue;
            if (mincore((void*) (base + off), (size_t) kRegion, vec.data()) != 0) continue;
            int res = 0;
            for (unsigned char c : vec) res += c & 1;
            if (res * 4 > (int) vec.size()) continue;
            used.push_back(off);
            out.push_back(off);
        }
        return (int) out.size() >= kPerPass / 2;
    };
    auto preadn = [&](uint8_t* dst, uint64_t off) {
        uint64_t done = 0;
        while (done < kRegion) {
            const ssize_t r = ::pread(fd_d, dst + done, (size_t) (kRegion - done), (off_t) (off + done));
            if (r < 0) { if (errno == EINTR) continue; return false; }
            if (r == 0) return false;
            done += (uint64_t) r;
        }
        return true;
    };
    double best_d = 0, best_c = 0;
    bool ok = true;
    for (int round = 0; round < kRounds && ok; ++round) {
        for (int mode = 0; mode < 2 && ok; ++mode) {
            std::vector<uint64_t> offs;
            if (!pick(offs)) { ok = false; break; }
            std::atomic<size_t> next{0};
            std::atomic<uint64_t> bytes{0};
            std::atomic<int> failed{0};
            const auto t0 = std::chrono::steady_clock::now();
            const auto deadline = t0 + std::chrono::milliseconds(1500);
            std::vector<std::thread> th;
            const int nthreads = mode == 0 ? kDirectThreads : kCachedThreads;
            for (int t = 0; t < nthreads; ++t) {
                th.emplace_back([&] {
                    void* buf = nullptr;
                    if (mode == 0 && posix_memalign(&buf, 4096, kRegion) != 0) { failed = 1; return; }
                    volatile uint8_t sink = 0;
                    for (;;) {
                        const size_t i = next.fetch_add(1);
                        if (i >= offs.size() || std::chrono::steady_clock::now() > deadline) break;
                        if (mode == 0) {
                            if (!preadn((uint8_t*) buf, offs[i])) { failed = 1; break; }
                        } else {
                            for (uint64_t pg = 0; pg < kRegion; pg += 4096) sink = (uint8_t) (sink + base[offs[i] + pg]);
                        }
                        bytes.fetch_add(kRegion);
                    }
                    std::free(buf);
                });
            }
            for (std::thread& x : th) x.join();
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (failed.load() != 0 || bytes.load() == 0 || secs <= 0) { ok = false; break; }
            const double bps = (double) bytes.load() / secs;
            (mode == 0 ? best_d : best_c) = std::max(mode == 0 ? best_d : best_c, bps);
            for (uint64_t off : offs) {
                (void) madvise((void*) (base + off), (size_t) kRegion, MADV_DONTNEED);
                (void) posix_fadvise(fd_b, (off_t) off, (off_t) kRegion, POSIX_FADV_DONTNEED);
            }
        }
    }
    cleanup();
    memo.ok = ok && best_d > 0 && best_c > 0;
    memo.direct_bps = best_d;
    memo.cached_bps = best_c;
    direct_bps = best_d;
    cached_bps = best_c;
    return memo.ok;
}
#endif

bool file_tier_unbuffered(const std::vector<std::string>& paths, uint64_t arena_bytes, uint64_t read_bytes,
                          std::string& why) {
#if defined(_WIN32)
    return experts_unbuffered(paths, arena_bytes, why, false, read_bytes);
#elif defined(__linux__)
    (void) paths;
    if (const char* env = std::getenv("HERO_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("HERO_UNBUFFERED_LOAD=") + env;
        return env[0] != '0';
    }
    uint64_t avail = 0;
    if (!detail::available_memory_bytes(avail)) {
        why = "the available RAM is unknown";
        return false;
    }

    bool old_rule = false;
#if defined(HERO_HIP_GFX906)
    old_rule = true;
#endif
    if (const char* r = std::getenv("HERO_FILE_CACHE_OLD_RULE"); r != nullptr && r[0] != '\0') old_rule = r[0] != '0';
    const bool keepable = old_rule
        ? hero::platform::file_cache_keeps(avail, arena_bytes, read_bytes)
        : hero::platform::file_cache_keeps(avail, arena_bytes, read_bytes, 1ull << 30, 0.05, 3ull << 29);
    char msg[256];
    std::snprintf(msg, sizeof msg, "%.1f GiB available, %.1f GiB of it still to be taken by the RAM copy, %.1f GiB "
                  "of experts read from the files: the file cache %s keep the ones that come back",
                  (double) avail / (1ull << 30), (double) arena_bytes / (1ull << 30), (double) read_bytes / (1ull << 30),
                  keepable ? "can" : "cannot");
    why = msg;

    if (keepable && !old_rule && read_bytes > 0) {
        const char* pe = std::getenv("HERO_FILE_TIER_PROBE");
        const uint64_t margin = 1ull << 30;
        const double room = avail > arena_bytes + margin ? (double) (avail - arena_bytes - margin) : 0.0;
        const double held = room / (double) read_bytes;
        if (!(pe != nullptr && pe[0] == '0') && held < 0.5) {
            double d = 0, c = 0;
            char pm[256];
            if (file_tier_probe(paths, d, c)) {
                const bool direct = hero::platform::file_tier_prefers_direct(held, d, c);
                std::snprintf(pm, sizeof pm, "; the cache holds %.0f%% of the read set, direct reads %.2f GB/s, cached-path reads "
                              "%.2f GB/s (%.2fx): %s", held * 100.0, d / 1e9, c / 1e9, d / c,
                              direct ? "the file tier reads unbuffered" : "the file cache stays");
                why += pm;
                return direct;
            }
            why += "; the drive probe could not run, the file cache stays";
        }
    }
    return !keepable;
#else
    (void) paths; (void) arena_bytes; (void) read_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

}

FileExpertSource::~FileExpertSource() { close(); }

#if defined(__linux__)
namespace {

uint64_t resident_in(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    static thread_local std::vector<unsigned char> vec;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n + 4095) & ~(uintptr_t) 4095;
    vec.resize((size_t) ((e - a) / 4096));
    if (mincore((void*) a, (size_t) (e - a), vec.data()) != 0) return 0;
    uint64_t pages = 0;
    for (unsigned char c : vec) pages += c & 1;
    return std::min<uint64_t>(n, pages * 4096);
}

uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n - 1) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    for (uintptr_t x : at) {
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}
bool resident_sampled_n(const uint8_t* p, uint64_t n) { return resident_sampled(p, n) >= n; }

bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}
}
#endif

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (!role_ptr_.empty()) {
        if (unmapped_) return 0;
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            const size_t f = (size_t) role_file_[i];
            out[r] = {p, per, f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (p - maps_[f].base), at};
            at += per;
        }
        return 3;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return 0;
    out[0] = {b, layer_blob_bytes_[(size_t) layer], io_fds_.empty() ? -1 : io_fds_[0], (uint64_t) (b - base_), 0};
    return 1;
}

uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const {
    total = 0;
#if defined(__linux__)
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_in(sp[i].p, sp[i].n) : resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    c.cached_bytes = io_cached_.load(std::memory_order_relaxed);
    c.uncached_bytes = io_uncached_.load(std::memory_order_relaxed);
    c.pread_bytes = io_pread_bytes_.load(std::memory_order_relaxed);
    c.pread_us = io_pread_us_.load(std::memory_order_relaxed);
    c.pread_n = io_pread_n_.load(std::memory_order_relaxed);
    c.pf_jobs = io_pf_jobs_.load(std::memory_order_relaxed);
    c.pf_demand = io_pf_demand_.load(std::memory_order_relaxed);
    c.pf_read_blobs = io_pf_blobs_.load(std::memory_order_relaxed);
    c.pf_resident_skips = io_pf_skips_.load(std::memory_order_relaxed);
    c.pf_dropped = io_pf_dropped_.load(std::memory_order_relaxed);
    c.pf_used = io_pf_used_.load(std::memory_order_relaxed);
    c.pf_unused = io_pf_unused_.load(std::memory_order_relaxed);
    c.crit_us = io_crit_us_.load(std::memory_order_relaxed);
    c.crit_n = io_crit_n_.load(std::memory_order_relaxed);
    c.pf_bytes = io_pf_bytes_.load(std::memory_order_relaxed);
    c.pf_used_bytes = io_pf_used_bytes_.load(std::memory_order_relaxed);
    c.pf_late = io_pf_late_.load(std::memory_order_relaxed);
    c.pf_rej_conf = io_pf_rej_conf_.load(std::memory_order_relaxed);
    c.pf_rej_budget = io_pf_rej_budget_.load(std::memory_order_relaxed);
    if (io_sched_) {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(io_mu_));
        c.pf_budget_bytes = io_budget_now();
    }
    return c;
}

uint64_t FileExpertSource::io_budget_now() const {
    if (io_budget_fixed_ > 0) return io_budget_fixed_;
    if (io_bw_ <= 0.0 || io_win_us_ <= 0.0) return 256ull << 20;
    const double b = io_bw_ * (double) std::max(1, io_threads_) * io_win_us_ * io_budget_frac_ * io_scale_;
    return (uint64_t) std::max(16.0 * 1048576.0, b);
}

void FileExpertSource::io_window_tick() {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(io_mu_);
    if (io_win_t0_.time_since_epoch().count() != 0) {
        const double us = std::chrono::duration<double, std::micro>(now - io_win_t0_).count();
        io_win_us_ = io_win_us_ <= 0.0 ? us : 0.8 * io_win_us_ + 0.2 * us;
    }
    io_win_t0_ = now;
    io_win_bytes_ = 0;

    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - io_prev_pf_, du = used - io_prev_used_;
    io_prev_pf_ = pf;
    io_prev_used_ = used;
    if (io_target_ > 0.0 && dpf > 0) {
        const double u = std::min(1.0, (double) du / (double) dpf);
        io_useful_ = io_useful_ < 0.0 ? u : 0.8 * io_useful_ + 0.2 * u;
        io_scale_ = io_useful_ < io_target_ ? std::max(0.05, io_scale_ * 0.7) : std::min(1.0, io_scale_ * 1.1);
    }
}

void FileExpertSource::warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) {
    if (!io_sched_ || !io_pf_ || !direct_.empty() || !io_ahead_ || !gate_open()) { warm(layer, experts, n); return; }
    if (n <= 0 || layer < 0 || layer >= n_layers_) return;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    const uint64_t deadline = io_epoch_.load(std::memory_order_relaxed) + (uint64_t) std::max(1, ahead);
    bool any = false;
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        const uint64_t budget = io_budget_now();
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            warm_count_.fetch_add(1, std::memory_order_relaxed);
            const double pressure = std::min(1.0, (double) io_q_bytes_ / (double) std::max<uint64_t>(1, budget));
            const double bar = (double) io_minconf_ + (1.0 - (double) io_minconf_) * pressure;
            const float c = conf != nullptr ? conf[j] : 1.0f;
            if ((double) c < bar) { io_pf_rej_conf_.fetch_add(1, std::memory_order_relaxed); continue; }
            if (io_win_bytes_ + bytes > budget) { io_pf_rej_budget_.fetch_add(1, std::memory_order_relaxed); continue; }
            bool dup = false;
            for (const IoJob& q : io_jobs_)
                if (q.layer == (int32_t) layer && q.expert == (int32_t) e) { dup = true; break; }
            if (dup) continue;
            io_jobs_.push_back({(int32_t) layer, (int32_t) e, c, deadline, bytes});
            io_q_bytes_ += bytes;
            io_win_bytes_ += bytes;
            any = true;
        }
    }
    if (any) io_cv_.notify_all();
}

void FileExpertSource::set_io_prefetch(bool on, int threads) {
    io_stop();
#if defined(__linux__)
    if (!on) return;
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) return;
    std::vector<int> fds;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        fds.push_back(fd);
    }
    io_fds_ = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    if (!warm_stamp_) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    io_threads_ = threads > 0 ? threads : 8;
    if (const char* v = std::getenv("HERO_IO_PF_AHEAD")) io_ahead_ = std::atoi(v) != 0;
    {
        const char* v = std::getenv("HERO_IO_PF_STAGE");
        io_fill_ = role_ptr_.empty() && !(v != nullptr && std::atoi(v) != 0);
    }
    io_pf_ = true;
    io_stats_ = true;
    io_quit_ = false;
    {
        const char* v = std::getenv("HERO_IO_PF_SCHED");
        io_sched_ = v != nullptr && std::atoi(v) != 0;
        if (const char* m = std::getenv("HERO_IO_PF_MINCONF")) io_minconf_ = (float) std::clamp(std::atof(m), 0.0, 1.0);
        if (const char* m = std::getenv("HERO_IO_PF_BUDGET_MB")) io_budget_fixed_ = (uint64_t) std::max(0.0, std::atof(m) * 1048576.0);
        if (const char* m = std::getenv("HERO_IO_PF_BUDGET_FRAC")) io_budget_frac_ = std::clamp(std::atof(m), 0.01, 4.0);
        if (const char* m = std::getenv("HERO_IO_PF_TARGET")) io_target_ = std::clamp(std::atof(m), 0.0, 1.0);
        gate_on_ = true;
        if (const char* m = std::getenv("HERO_IO_PF_GATE"); m != nullptr && m[0] != '\0') gate_on_ = std::atoi(m) != 0;
        if (const char* m = std::getenv("HERO_IO_PF_GATE_LO")) gate_lo_ = std::clamp(std::atof(m), 0.0, 1.0);
        if (const char* m = std::getenv("HERO_IO_PF_GATE_HI")) gate_hi_ = std::clamp(std::atof(m), gate_lo_, 1.0);
        if (const char* m = std::getenv("HERO_IO_PF_GATE_USEFUL")) gate_min_useful_ = std::clamp(std::atof(m), 0.0, 1.0);
    }
    if (!pf_mark_) {
        pf_mark_.reset(new std::atomic<uint8_t>[(size_t) (n_layers_ * n_expert_)]);
        for (int64_t i = 0; i < n_layers_ * n_expert_; ++i) pf_mark_[(size_t) i].store(0, std::memory_order_relaxed);
    }
    for (int i = 0; i < io_threads_; ++i) io_workers_.emplace_back([this] { io_worker(); });
#else
    (void) on; (void) threads;
#endif
}

void FileExpertSource::io_stop() {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_quit_ = true;
        io_q_.clear();
        io_jobs_.clear();
        io_q_bytes_ = 0;
    }
    io_cv_.notify_all();
    for (std::thread& t : io_workers_)
        if (t.joinable()) t.join();
    io_workers_.clear();
#if defined(__linux__)
    for (int f : io_fds_) ::close(f);
#endif
    io_fds_.clear();
    io_pf_ = false;
    io_quit_ = false;
}

void FileExpertSource::io_enqueue(int64_t layer, int64_t expert, bool ahead) {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (io_q_.size() >= 512) {
            io_q_.pop_front();
            io_pf_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        io_q_.emplace_back((int32_t) layer, (int32_t) expert | (ahead ? kIoAhead : 0));
    }
    io_cv_.notify_one();
}

void FileExpertSource::io_worker() {
    hero::platform::name_this_thread("hero-io");
    for (;;) {
        int32_t layer, expert;
        bool ahead = true;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_quit_ || !io_q_.empty() || !io_jobs_.empty(); });
            if (io_quit_) return;
            if (io_sched_ && io_q_.empty() && !io_jobs_.empty()) {

                const uint64_t now = io_epoch_.load(std::memory_order_relaxed);
                size_t best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size();) {
                    if (io_jobs_[i].deadline <= now) {
                        io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[i].bytes);
                        io_jobs_[i] = io_jobs_.back();
                        io_jobs_.pop_back();
                        io_pf_late_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    ++i;
                }
                best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size(); ++i)
                    if (best == io_jobs_.size() || io_jobs_[i].deadline < io_jobs_[best].deadline ||
                        (io_jobs_[i].deadline == io_jobs_[best].deadline && io_jobs_[i].conf > io_jobs_[best].conf))
                        best = i;
                if (best == io_jobs_.size()) continue;
                layer = io_jobs_[best].layer;
                expert = io_jobs_[best].expert;
                io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[best].bytes);
                io_jobs_[best] = io_jobs_.back();
                io_jobs_.pop_back();
            } else {
                if (io_q_.empty()) continue;
                layer = io_q_.back().first;
                expert = io_q_.back().second & ~kIoAhead;
                ahead = (io_q_.back().second & kIoAhead) != 0;
                io_q_.pop_back();
            }
        }
        io_pf_jobs_.fetch_add(1, std::memory_order_relaxed);
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (complement_ready_ && resident_blob(index) != nullptr) continue;
        if (!override_.empty() && override_[index] != nullptr) continue;
        const auto tjob = std::chrono::steady_clock::now();

        auto note_rate = [&](uint64_t b) {
            if (b == 0) return;
            const double us = std::max(1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tjob).count());
            io_pf_bytes_.fetch_add(b, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(io_mu_);
            const double r = (double) b / us;
            io_bw_ = io_bw_ <= 0.0 ? r : 0.9 * io_bw_ + 0.1 * r;
        };
        if (io_fill_) {
#if defined(__linux__)
            static thread_local std::vector<uint8_t> scratch;
            Span sp[3];
            const int ns = spans(layer, expert, sp);
            bool any = false;
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || resident_sampled_n(sp[i].p, sp[i].n)) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = std::chrono::steady_clock::now();
                if (pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    any = true;
                    got += sp[i].n;
                }
            }
            if (any) {
                io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
                if (pf_mark_ && ahead) pf_mark_[index].store(1, std::memory_order_relaxed);
                note_rate(got);
            }
            else io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
#endif
            continue;
        }
        uint64_t total = 0;
        if (cached_bytes(layer, expert, total, false) >= total) {
            io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (stage_blob_ == 0) continue;
            const bool have = claim_stage((int64_t) layer * n_expert_ + expert, v, fill, true);
            if (have || !fill) continue;
            stage_pf_[v] = 1;
            dst = stage_buf_[v].get();
        }
        const bool ok = copy_from_files(layer, expert, dst);
        io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
        if (ok) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        if (ok) note_rate(layer_blob_bytes_[(size_t) layer]);
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_busy_[v] = 0;
            if (!ok) {
                stage_of_.erase(stage_key_[v]);
                stage_key_[v] = -1;
                stage_pf_[v] = 0;
            }
        }
        stage_cv_.notify_all();
    }
}

const uint8_t* FileExpertSource::io_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    if (io_fill_) {
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
        }
        return b;
    }
    bool have;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        have = stage_of_.find(key) != stage_of_.end();
    }
    if (!have) {

        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            io_cached_.fetch_add(total, std::memory_order_relaxed);
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
            return b;
        }
    }
    return staged_blob(layer, expert);
}

bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = hero::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / (uint64_t) hero::kernels::cpu::BLOB) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * (uint64_t) hero::kernels::cpu::BLOB;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t bytes = (uint64_t) hero::kernels::cpu::BLOB;
        const uint64_t layer_bytes = (uint64_t) n_expert * bytes;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = bytes;
        }
    } else {
        if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
            layout.fmt.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const size_t i = (size_t) layer;
            const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
            if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
                bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            layer_offsets[i] = layout.offset[i];
            layer_blob_bytes[i] = bytes;
            at += layer_bytes;
        }
        if (at != want) {
            err = "FileExpertSource: the native expert layout has an inconsistent size";
            return false;
        }
    }
    const std::string path = pack_dir + "/experts.bin";
    if (layout.native && !gguf_.empty() && !std::filesystem::exists(path)) {

        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_gguf(err)) { close(); return false; }
        record_inputs(path, gguf_, layout, true);
        return true;
    }

#if defined(_WIN32)

    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);

    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "FileExpertSource: cannot open " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        err = "FileExpertSource: cannot size " + path;
        return false;
    }
    if ((uint64_t) sz.QuadPart != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) sz.QuadPart, (unsigned long long) want);
        CloseHandle(f);
        err = buf;
        return false;
    }
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) {
        CloseHandle(f);
        err = "FileExpertSource: CreateFileMapping failed on " + path;
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(m);
        CloseHandle(f);
        err = "FileExpertSource: MapViewOfFile failed on " + path;
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (st.st_size < 0 || (uint64_t) st.st_size != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) (st.st_size < 0 ? 0 : st.st_size),
                      (unsigned long long) want);
        ::close(fd);
        err = buf;
        return false;
    }
    void* view = mmap(nullptr, (size_t) want, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
    fd_ = fd;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);
#endif
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    record_inputs(path, gguf_, layout, false);
    return true;
}

void FileExpertSource::close() {
    prefetch_end();
    ram_stop();
    io_stop();
    inputs_.clear();
    if (complement_arena_ != nullptr) {
        if (complement_pinned_ && !complement_registered_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_registered_) (void) cudaHostUnregister(complement_arena_);
            if (complement_locked_ > 0)
                hero::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            std::free(complement_arena_);
        }
    }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchange_storage_.clear();
    exchanges_ = 0;
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_bytes_ = 0;
    complement_offsets_.clear();
    complement_pinned_ = false;
    complement_partial_ = false;
    complement_registered_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    if (!maps_.empty()) {
        for (Map& m : maps_) {
#if defined(_WIN32)
            if (m.base != nullptr && !m.closed) UnmapViewOfFile((LPCVOID) m.base);
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
#else
            if (m.base != nullptr && !m.closed) munmap((void*) m.base, (size_t) m.bytes);
            if (m.fd >= 0) ::close(m.fd);
#endif
        }
        maps_.clear();
        base_ = nullptr;
        unmapped_ = false;
    }
    role_ptr_.clear();
    role_bytes_.clear();
    role_file_.clear();
    paths_.clear();
    for (void* h : direct_) close_direct(h);
    direct_.clear();
    for (void* h : pdirect_) close_direct(h);
    pdirect_.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);

        if (!stage_ev_.empty()) (void) cudaDeviceSynchronize();
        stage_free_events();
        stage_buf_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
        stage_seq_ = 0;
        epoch_ = 0;
        last_layer_ = -1;
        stage_grew_ = false;
    }
    ram_reads_.store(0);
    warm_stamp_.reset();
    warm_hits_.store(0);
    warm_count_.store(0);
    file_read_bytes_.store(0);
    file_blob_bytes_.store(0);
    file_us_.store(0);
    io_cached_.store(0); io_uncached_.store(0); io_pread_bytes_.store(0); io_pread_us_.store(0); io_pread_n_.store(0);
    io_pf_jobs_.store(0); io_pf_blobs_.store(0); io_pf_skips_.store(0); io_pf_dropped_.store(0);
    io_pf_used_.store(0); io_pf_unused_.store(0); io_crit_us_.store(0); io_crit_n_.store(0);
#if defined(_WIN32)
    if (base_ != nullptr && !unmapped_) UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = false;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    mapping_ = nullptr;
    file_ = nullptr;
#else
    if (base_ != nullptr) munmap((void*) base_, (size_t) mapped_bytes_);
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}

bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) hero::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}

bool FileExpertSource::open_gguf(std::string& err) {
    const auto& lay = hero::kernels::cpu::expert_layout();
    if (!check_experts_gguf(gguf_, lay, err)) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf_.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf_.substr(0, cut + 1);
    std::map<std::string, size_t> index;
    role_ptr_.assign((size_t) (3 * n_layers_), nullptr);
    role_bytes_.assign((size_t) (3 * n_layers_), 0);
    role_file_.assign((size_t) (3 * n_layers_), 0);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * l + r);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf_;
            auto it = index.find(path);
            if (it == index.end()) {
                Map m;
#if defined(_WIN32)
                const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
                std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
                if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
                HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       FILE_ATTRIBUTE_NORMAL, nullptr);
                LARGE_INTEGER sz{};
                if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz)) {
                    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                HANDLE mh = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
                void* view = mh != nullptr ? MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
                if (view == nullptr) {
                    if (mh != nullptr) CloseHandle(mh);
                    CloseHandle(f);
                    err = "FileExpertSource: cannot map " + path;
                    return false;
                }
                m.file = f;
                m.mapping = mh;
                m.bytes = (uint64_t) sz.QuadPart;
                m.base = (const uint8_t*) view;
#else
                const int fd = ::open(path.c_str(), O_RDONLY);
                struct stat st{};
                if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
                    if (fd >= 0) ::close(fd);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                void* view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: cannot map " + path; return false; }
                m.fd = fd;
                m.bytes = (uint64_t) st.st_size;
                m.base = (const uint8_t*) view;
#endif
                maps_.push_back(m);
                paths_.push_back(path);
                it = index.emplace(path, maps_.size() - 1).first;
            }
            const Map& m = maps_[it->second];
            role_file_[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i], bytes = per[r] * (uint64_t) n_expert_;
            if (at > m.bytes || bytes > m.bytes - at) {
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr_[i] = m.base + (size_t) at;
            role_bytes_[i] = per[r];
        }
    }
    base_ = maps_.front().base;
    warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if (!direct_.empty()) {
        const Fill f{0, layer, expert, dst};
        if (read_direct(&f, 1)) return true;
        direct_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    }
#if defined(__linux__)
    if (io_pf_ || io_stats_) {
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            const uint64_t res = resident_in(sp[i].p, sp[i].n);
            io_cached_.fetch_add(res, std::memory_order_relaxed);
            io_uncached_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            const bool dec = in_decode();
            if (gate_on_ && dec) {
                gate_c_.fetch_add(res, std::memory_order_relaxed);
                gate_u_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            }
            if (io_pf_ && res < sp[i].n && sp[i].fd >= 0 && !(dec && !gate_open())) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = pread_full(sp[i].fd, dst + sp[i].at, sp[i].n, sp[i].off);
                io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                       std::memory_order_relaxed);
                io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                if (ok) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    continue;
                }
            }
            std::memcpy(dst + sp[i].at, sp[i].p, (size_t) sp[i].n);
        }
        if (ns > 0) return true;
    }
#endif
    if (!role_ptr_.empty()) {
        if (unmapped_) return false;
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            std::memcpy(dst + at, role_ptr_[i] + (size_t) ((uint64_t) expert * per), (size_t) per);
            at += per;
        }
        return true;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    std::memcpy(dst, b, (size_t) layer_blob_bytes_[(size_t) layer]);
    return true;
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::open_direct(std::string& why) {
#if defined(_WIN32)
    for (const std::string& path : paths_) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            why += "; cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) +
                   "), read through the file cache";
            for (void* d : direct_) CloseHandle((HANDLE) d);
            direct_.clear();
            return false;
        }
        direct_.push_back(h);
    }
    if (role_ptr_.empty()) {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#elif defined(__linux__)

    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why += "; cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + "), read through the file cache";
            for (void* d : direct_) close_direct(d);
            direct_.clear();
            return false;
        }
        direct_.push_back((void*) (intptr_t) fd);
    }
    if (role_ptr_.empty()) {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#else
    (void) why;
    return false;
#endif
}

bool FileExpertSource::open_prompt_direct(std::string& why) {
#if defined(__linux__)
    if (base_ == nullptr || paths_.empty()) { why = "no expert files open"; return false; }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    if (!pdirect_.empty()) return true;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why = "cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + ")";
            for (void* d : pdirect_) close_direct(d);
            pdirect_.clear();
            return false;
        }
        pdirect_.push_back((void*) (intptr_t) fd);
    }
    return true;
#else
    why = "Linux only (NTFS serves unbuffered reads of a mapped file one at a time)";
    return false;
#endif
}

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) {
        why = !direct_.empty() ? "already unbuffered" : "no expert files open";
        return !direct_.empty();
    }

    const uint64_t experts = expert_bytes();
    const uint64_t arena = std::min(ram_bytes, experts);
    if (!file_tier_unbuffered(paths_, arena, experts - arena, why)) return false;
    return open_direct(why);
#else
    (void) ram_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::recheck_unbuffered(std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (const char* env = std::getenv("HERO_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("HERO_UNBUFFERED_LOAD=") + env;
        return !direct_.empty();
    }
    if (base_ == nullptr || paths_.empty()) {
        why = "no expert files open";
        return false;
    }

    const uint64_t experts = expert_bytes();
    const uint64_t read = experts > complement_bytes_ ? experts - complement_bytes_ : 0;
    std::string w;
    const bool ub = file_tier_unbuffered(paths_, 0, read, w);
    char head[96];
    std::snprintf(head, sizeof head, "re-checked with the RAM copy built (%.2f GiB): ",
                  (double) complement_bytes_ / 1073741824.0);
    why = head + w;
    if (ub == !direct_.empty()) return ub;
    if (ub) return open_direct(why);

    for (void* d : direct_) close_direct(d);
    direct_.clear();
    return false;
#else
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::drop_mapping(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (!role_ptr_.empty() || !maps_.empty()) {

        if (unmapped_) { why = "already closed"; return true; }
        for (Map& m : maps_) {
            if (m.closed) continue;
            if (m.base != nullptr && !UnmapViewOfFile((LPCVOID) m.base)) { why = "UnmapViewOfFile failed"; return false; }
            m.closed = true;
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
        unmapped_ = true;
        char note[160];
        std::snprintf(note, sizeof note, "%zu GGUF shard%s unmapped; every expert outside RAM and VRAM is read unbuffered",
                      maps_.size(), maps_.size() == 1 ? "" : "s");
        why = note;
        return true;
    }
    if (base_ == nullptr || unmapped_) { why = base_ == nullptr ? "not open" : "already closed"; return unmapped_; }
    if (!UnmapViewOfFile((LPCVOID) base_)) { why = "UnmapViewOfFile failed"; return false; }
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;

    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    why = "every expert outside RAM and VRAM is read unbuffered";
    return true;
#else

    const char* t = std::getenv("HERO_TEST_UNMAP_GGUF");
    if (t == nullptr || t[0] == '\0' || std::atoi(t) == 0 || role_ptr_.empty()) { why = "not Windows"; return false; }
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    for (Map& m : maps_) {
        if (m.closed) continue;
        if (m.base != nullptr && munmap((void*) m.base, (size_t) m.bytes) != 0) { why = "munmap failed"; return false; }
        m.closed = true;
        if (m.fd >= 0) ::close(m.fd);
        m.fd = -1;
    }
    unmapped_ = true;
    why = std::to_string(maps_.size()) + " GGUF shard(s) unmapped (HERO_TEST_UNMAP_GGUF); every expert outside RAM and VRAM is read unbuffered";
    return true;
#endif
}

bool FileExpertSource::begin_startup_unbuffered(std::string& why) {
#if defined(_WIN32)
    if (const char* v = std::getenv("HERO_STARTUP_UNBUFFERED"); v != nullptr && v[0] != '\0' && std::atoi(v) == 0) {
        why = "HERO_STARTUP_UNBUFFERED=0";
        return false;
    }
    if (base_ == nullptr || unmapped_ || startup_ub_ || !role_ptr_.empty() || !maps_.empty() || paths_.size() != 1 ||
        layer_blob_bytes_.empty()) {
        why = "experts.bin only";
        return false;
    }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* m = mapped_blob(0, 0);
    if (m == nullptr) { why = "the first blob is not mapped"; return false; }
    const std::vector<uint8_t> ref(m, m + (size_t) layer_blob_bytes_[0]);

    UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    std::string fail;
    if (open_direct(fail)) {

        std::vector<uint8_t> probe(ref.size());
        const Fill f{0, 0, 0, probe.data()};
        if (read_direct(&f, 1) && std::memcmp(probe.data(), ref.data(), ref.size()) == 0) {
            startup_ub_ = true;
            startup_blob_bytes_ = file_blob_bytes_.load();
            startup_us_ = file_us_.load();
            char note[96];
            std::snprintf(note, sizeof note, "the view closed until the RAM copy is built; %.0f ms",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            why = note;
            return true;
        }
        fail = "an unbuffered read of the first blob failed or differed from the mapping";
        for (void* d : direct_) close_direct(d);
        direct_.clear();
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_blob_ = 0;
    }
    std::string again;
    why = map_view(again) ? fail : fail + "; " + again;
    return false;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::end_startup_unbuffered(std::string& why) {
    if (!startup_ub_) return true;
    startup_ub_ = false;

    if (!map_view(why)) {
        why += ": the file tier reads it unbuffered";
        return false;
    }
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_buf_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
    }
    file_blob_bytes_.store(startup_blob_bytes_);
    file_us_.store(startup_us_);
    return true;
}

bool FileExpertSource::map_view(std::string& why) {
#if defined(_WIN32)

    const std::string& path = paths_.front();
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    LARGE_INTEGER sz{};
    const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == mapped_bytes_;
    HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (view == nullptr) {
        why = f != INVALID_HANDLE_VALUE && !same
                  ? std::string("experts.bin changed size since it was opened")
                  : "experts.bin could not be mapped again (error " + std::to_string((unsigned long long) GetLastError()) + ")";
        if (m != nullptr) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    unmapped_ = false;
    return true;
#else
    why = "Windows only";
    return false;
#endif
}

void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) {
    if ((role_ptr_.empty() && !io_pf_) || n <= 0 || layer < 0 || layer >= n_layers_) return;
    uint32_t stamp;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stamp = (uint32_t) epoch_ + 1;
    }
#if defined(_WIN32)
    using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const Pvm pvm = (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
#endif
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        warm_count_.fetch_add(1, std::memory_order_relaxed);
        if (io_pf_ && direct_.empty() && gate_open()) {
            if (io_ahead_) io_enqueue(layer, e, true);
            continue;
        }
        if (role_ptr_.empty() || unmapped_) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_bytes_[i]);
#if defined(_WIN32)
            ranges.push_back({(PVOID) p, (SIZE_T) role_bytes_[i]});
#else
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            (void) madvise((void*) a, (size_t) ((uintptr_t) p + role_bytes_[i] - a), MADV_WILLNEED);
#endif
        }
    }
#if defined(_WIN32)
    if (pvm != nullptr && !ranges.empty()) (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
#endif
}

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) {
    (void) ids;
    (void) k;
    if (!staged()) return;
    bool new_window = false;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        if (layer != last_layer_) {
            ++epoch_;
            new_window = layer < last_layer_;
            last_layer_ = layer;
            io_epoch_.store(epoch_, std::memory_order_relaxed);
        }
    }
    if (new_window && io_sched_) io_window_tick();
    if (new_window && gate_on_ && in_decode()) { gate_capacity(); gate_tick(); }
}

bool FileExpertSource::transient(int64_t layer, int64_t expert) const {

    if ((role_ptr_.empty() && direct_.empty()) || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr)
        return false;
    return override_.empty() || override_[index] == nullptr;
}

double FileExpertSource::cached_share(int64_t samples) const {
#if defined(__linux__)
    if (role_ptr_.empty() || unmapped_ || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return -1.0;

    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a), np = (len + pg - 1) / pg;
            vec.assign(np, 0);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
#else
    (void) samples;
    return -1.0;
#endif
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (complement_ready_) {
        const uint8_t* held =
            resident_blob(index);
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

bool FileExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if ((direct_.empty() && pdirect_.empty()) || n <= 1) return ExpertSource::copy_blobs(layers, experts, dst, n);
    thread_local std::vector<Fill> fills;
    fills.clear();
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t l = layers[i], e = experts[i];
        if (base_ == nullptr || dst[i] == nullptr || l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return false;
        const size_t index = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ &&
            (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) {
            if (!copy_blob(l, e, dst[i])) return false;
            continue;
        }
        fills.push_back({0, l, e, dst[i]});
        bytes += layer_blob_bytes_[(size_t) l];
    }
    if (fills.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!read_direct(fills.data(), fills.size()))
        for (const Fill& f : fills)
            if (!copy_from_files(f.layer, f.e, f.dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (!role_ptr_.empty()) return nullptr;
    if (unmapped_) return nullptr;
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

uint64_t FileExpertSource::release(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    static const bool enabled = [] {
        const char* v = std::getenv("HERO_FILE_RELEASE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || base_ == nullptr || unmapped_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return 0;
    static const uint64_t page = [] {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return (uint64_t) info.dwPageSize;
    }();

    auto trim = [&](const uint8_t* p, uint64_t bytes) -> uint64_t {
        const uint64_t misalignment = (uintptr_t) p % page;
        const uint64_t skip = misalignment == 0 ? 0 : page - misalignment;
        if (bytes <= skip) return 0;
        const uint64_t whole = (bytes - skip) / page * page;
        if (whole == 0) return 0;
        SetLastError(ERROR_SUCCESS);
        if (!VirtualUnlock((LPVOID) (p + (size_t) skip), (SIZE_T) whole)) {
            const DWORD error = GetLastError();

            if (error != ERROR_NOT_LOCKED) {
                std::fprintf(stderr, "FileExpertSource: cannot trim mapped pages for layer %lld expert %lld "
                                     "(%llu bytes, Windows error %lu)\n",
                             (long long) layer, (long long) expert, (unsigned long long) whole,
                             (unsigned long) error);
                std::fflush(stderr);
                return 0;
            }
        }
        return whole;
    };
    if (role_ptr_.empty()) {
        const uint8_t* p = mapped_blob(layer, expert);
        return p == nullptr ? 0 : trim(p, layer_blob_bytes_[(size_t) layer]);
    }
    uint64_t bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        bytes += trim(role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]), role_bytes_[i]);
    }
    return bytes;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size()) return nullptr;
    return resident_blob(index);
}

const uint8_t* FileExpertSource::blob_stable(int64_t layer, int64_t expert) {
    if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
        if (complement_ready_ && layer >= 0 && expert >= 0 && layer < n_layers_ && expert < n_expert_) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr)) return blob(layer, expert);
        }
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        return b;
    }
    return blob(layer, expert);
}

int FileExpertSource::blob_parts(int64_t layer, int64_t expert, BlobPart* out) {

    if (role_ptr_.empty() || !direct_.empty() || io_pf_ || unmapped_ || base_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return 0;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && (resident_blob(index) != nullptr || (!override_.empty() && override_[index] != nullptr))) return 0;
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    for (int i = 0; i < ns; ++i) out[i] = {sp[i].p, sp[i].n, sp[i].at};
    if (ns > 0) {
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        ++reads_;
    }
    return ns;
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = resident_blob(index);
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (io_pf_ && role_ptr_.empty() && direct_.empty()) {
            result = io_blob(layer, expert);
        } else if (staged()) {
            result = staged_blob(layer, expert);
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr) {
                file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
#if defined(__linux__)
                if (io_stats_) {
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(layer, expert, total);
                    io_cached_.fetch_add(c, std::memory_order_relaxed);
                    io_uncached_.fetch_add(total - c, std::memory_order_relaxed);
                }
#endif
            }
        }
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) reads_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || !complement_pinned_ || complement_host_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;

    const size_t at_index = !soft_in_.empty() && soft_in_[index] != SIZE_MAX ? soft_in_[index] : index;
    if (at_index >= complement_offsets_.size() || complement_offsets_[at_index] == kNoComplement) return false;

    return !complement_partial_ ||
           complement_offsets_[at_index] + layer_blob_bytes_[(size_t) layer] <= complement_pin_limit_;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert) || complement_device_ == nullptr) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).device;
    if (!soft_in_.empty() && soft_in_[index] != SIZE_MAX)
        return override_.empty() || override_[index] == nullptr || xstage_dev_ == nullptr
                   ? nullptr : xstage_dev_ + (size_t) (override_[index] - xstage_);
    return complement_device_ + (size_t) complement_offsets_[index];
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}

}
