#pragma once

#include "hero/core/expert_source.hpp"
#include "hero/platform/aux_cpus.hpp"
#include "hero/platform/thread_name.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace hero::prefill {

inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("HERO_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}

inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("HERO_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(_WIN32)
        return false;
#else
        return true;
#endif
    }();
    return v;
}

class Stager {
public:
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };

private:
    int ring_size = 16;

    static constexpr int kMaxBatch = 32;
    int batch = 1;

    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;

    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;

    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

public:
    bool init(size_t blob_bytes, int nthreads, bool files) {
        if (files) ring_size = 4 * nthreads;
        if (const char* v = std::getenv("HERO_STAGER_RING")) ring_size = std::clamp(std::atoi(v), 2, 256);
        const char* bv = std::getenv("HERO_STAGER_BATCH");
        const int want = bv ? std::atoi(bv) : files ? 8 : 1;
        batch = std::clamp(want, 1, std::min(kMaxBatch, ring_size));
        buf.assign((size_t) ring_size, nullptr);
        pinned.assign((size_t) ring_size, 0);
        dma_done.assign((size_t) ring_size, nullptr);
        pageable.resize(ring_size);
        for (int i = 0; i < ring_size; ++i) {
            pinned[i] = !force_pageable() && cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], stager_sleep() ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                      : cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this] {

                hero::platform::name_this_thread("hero-stage");
                static const bool keep = [] { const char* v = std::getenv("HERO_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) hero::aux_cpus::note_owned_thread();
                else hero::aux_cpus::pin_current_thread();
                work();
            });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < ring_size; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }

private:
    void wait_for_buffer(int i) {
        if (i >= ring_size) {
#if defined(__cpp_lib_atomic_wait)
            if (stager_sleep())
                for (int x; (x = issued.load(std::memory_order_acquire)) <= i - ring_size;) issued.wait(x);
            else
#endif
                while (issued.load(std::memory_order_acquire) <= i - ring_size) std::this_thread::yield();

            while (!ready[(size_t) (i - ring_size)].load(std::memory_order_acquire)) std::this_thread::yield();
        }

        cudaEventSynchronize(dma_done[i % ring_size]);
    }

    void copy_jobs(int j, int k) {
        int32_t rl[kMaxBatch], re[kMaxBatch];
        uint8_t* rd[kMaxBatch];
        size_t nr = 0;
        core::ExpertSource* from = nullptr;
        for (int i = j; i < j + k; ++i) {
            if (skipped[(size_t) i].load(std::memory_order_acquire)) continue;
            const Job& jb = jobs[(size_t) i];
            if (jb.from == nullptr) { std::memcpy(buf[i % ring_size], jb.src, jb.bytes); continue; }
            from = jb.from;
            rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % ring_size]; ++nr;
        }
        if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
            std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d\n", re[0], rl[0]);
            std::abort();
        }
        for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
    }

    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);

                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) wait_for_buffer(i);
                copy_jobs(j, k);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }

public:
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
            skipped.reset(new std::atomic<char>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ready[i].store(0, std::memory_order_relaxed);
            skipped[i].store(0, std::memory_order_relaxed);
        }
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }

    void skip(int j) { skipped[(size_t) j].store(1, std::memory_order_release); }

    void pass(int j) {
        if (issued.load(std::memory_order_relaxed) < j) {
            issued.store(j, std::memory_order_release);
#if defined(__cpp_lib_atomic_wait)
            issued.notify_all();
#endif
        }
    }

    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf[j % ring_size];
    }

    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % ring_size], copy);
        issued.store(j + 1, std::memory_order_release);
#if defined(__cpp_lib_atomic_wait)
        issued.notify_all();
#endif
    }

    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);
        issued.store(1 << 30, std::memory_order_release);
#if defined(__cpp_lib_atomic_wait)
        issued.notify_all();
#endif
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

struct StagerDone {
    Stager* st;
    ~StagerDone() { if (st) st->finish(); }
};

struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    cudaEvent_t ev = nullptr;
    void init(size_t count) {
        if (p || force_pageable()) return;
        if (cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
            return;
        }
        n = count;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(p);
            p = nullptr;
            n = 0;
            ev = nullptr;
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (cudaEventSynchronize(ev) != cudaSuccess) return false;
        std::memcpy(p, src, bytes);
        return cudaMemcpyAsync(dst, p, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaEventRecord(ev, s) == cudaSuccess;
    }
    void release() {
        if (ev) cudaEventDestroy(ev);
        if (p) cudaFreeHost(p);
        p = nullptr;
        ev = nullptr;
        n = 0;
    }
};

}
