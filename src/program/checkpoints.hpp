#pragma once

#include "hero/core/conversation_snapshot.hpp"
#include "hero/core/session.hpp"
#include "hero/platform/aux_cpus.hpp"
#include "hero/platform/thread_name.hpp"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif
#include <algorithm>
#include <vector>

namespace hero::program {

using ImgKey = hero::core::ConversationImageKey;
using ConvCheckpoint = hero::core::ConversationCheckpoint;

using ConvStateSizes = hero::core::ConversationStateSizes;

inline ConvStateSizes conv_state_sizes(const hero::core::ModelGeometry& g, const hero::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;

    hero::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

inline bool checkpoint_save(ConvCheckpoint& c, const hero::core::SessionState& ss, const hero::core::ModelGeometry& g) {
    std::string error;
    if (hero::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    std::fprintf(stderr, "hero serve: checkpoint save: %s\n", error.c_str());
    return false;
}

inline bool checkpoint_failure_is_survivable() {
    (void) cudaGetLastError();
    return cudaDeviceSynchronize() == cudaSuccess;
}

inline bool checkpoint_restore(const ConvCheckpoint& c, hero::core::SessionState& ss, const hero::core::ModelGeometry& g) {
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

}
