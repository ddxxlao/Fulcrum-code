#pragma once

#include "hero/core/expert_cache.hpp"
#include "hero/core/expert_nibble.hpp"
#include "hero/core/expert_source.hpp"
#include "hero/core/on_device.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include "hero/kernels/elementwise.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace hero::program {

inline bool pin_blobs_on() {
#if (defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)) && !defined(_WIN32)
    static const bool on = std::getenv("HERO_ARENA_MMAP") && std::getenv("HERO_ARENA_MMAP")[0] == '1';
    return on;
#else
    return false;
#endif
}

inline cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st) {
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
inline int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) {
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
inline void unpin_blobs(std::vector<void*>& v) {
    for (void* p : v) (void) cudaHostUnregister(p);
    (void) cudaGetLastError();
    v.clear();
}

inline bool refill_blocking() {
    static const bool v = std::getenv("HERO_REFILL_BLOCKING") != nullptr;
    return v;
}

struct SwapHome {
    hero::core::ExpertCache* cache;
    cudaStream_t stream;
    int dev;
};
template <class Swap, class Locate>
inline bool resident_stage_swaps(hero::core::FileExpertSource& src, const std::vector<int32_t>& host_res,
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
        hero::core::nibble::guard_raw(s.layer, "the adaptive tier's copy back (resident_stage_swaps)");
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
inline bool adapt_nowait() {
    static const bool v = [] { const char* e = std::getenv("HERO_ADAPT_NOWAIT"); return e && e[0] == '1'; }();
    return v;
}

inline int adapt_lag() {
    static const int v = [] { const char* e = std::getenv("HERO_ADAPT_LAG"); return e ? std::max(1, std::atoi(e)) : 1; }();
    return v;
}

inline bool adapt_overlap() {
    static const bool v = [] {
        const char* e = std::getenv("HERO_ADAPT_OVERLAP");

        return e && e[0] == '1';
    }();
    return v;
}

inline bool adapt_evict_sync() {
    static const bool v = [] { const char* e = std::getenv("HERO_ADAPT_EVICT_SYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

inline int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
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

inline int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    for (size_t k = 0; k < idx.size(); ++k) {
        pairs[2 * k] = idx[k];
        pairs[2 * k + 1] = host_res[(size_t) idx[k]];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (int64_t) idx.size();
}

inline int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) {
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

}
