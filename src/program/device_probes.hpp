#pragma once

#include "hero/core/expert_source.hpp"
#include "hero/kernels/cpu/expert.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include "hero/kernels/cpu/pool.hpp"
#include "hero/kernels/gfx_arch.hpp"
#include "hero/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace hero::program {

inline bool pcie_auto_split_ok() {
    static const bool on = [] { const char* v = std::getenv("HERO_PCIE_AUTO_SPLIT"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

inline bool decode_defaults_arch_ok() {
#if defined(HERO_USE_HIP)
    int dev = 0;
    cudaDeviceProp p{};
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           hero::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
#else
    return true;
#endif
}

inline bool mtp_first_default_on() {
#if defined(HERO_USE_HIP)
    return decode_defaults_arch_ok();
#else
    return false;
#endif
}

inline bool pcie_share_gfx12_default() {
#if defined(HERO_USE_HIP)
    return decode_defaults_arch_ok();
#else
    return false;
#endif
}

inline bool pcie_auto_fork_arch_ok() {
#if defined(HERO_USE_HIP)
    const char* pfd = std::getenv("HERO_PCIE_FRAC_DEFAULT");
    return pfd != nullptr && std::strcmp(pfd, "auto") == 0;
#else
    return false;
#endif
}

inline double measure_h2d(std::string* samples) {
    using Clock = std::chrono::steady_clock;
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
    return bw;
}

inline hero::kernels::cpu::PoolAffinity measure_pool_affinity(hero::core::ExpertSource* src, int workers, bool host_works,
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

inline double ple_direct_rows_per_s(hero::kernels::PleTable& t) {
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

}
