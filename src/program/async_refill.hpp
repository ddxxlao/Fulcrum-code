#pragma once

#include "hero/program/options.hpp"
#include "hero/program/expert_swaps.hpp"
#include "hero/core/expert_source.hpp"
#include "hero/core/expert_cache.hpp"
#include "hero/core/expert_nibble.hpp"
#include "hero/core/on_device.hpp"
#include "hero/platform/aux_cpus.hpp"
#include "hero/platform/thread_name.hpp"
#include "hero/kernels/cpu/pool.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace hero::program {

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
            done_.store(false, std::memory_order_release);
        }
        cv_.notify_one();
    }
    bool idle() const { return done_.load(std::memory_order_acquire); }
    void wait() {
        if (idle()) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return idle(); });
    }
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
                cv_.wait(lk, [&] { return job_ || quit_; });
                if (!job_) return;
                f.swap(job_);
            }
            f();
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_.store(true, std::memory_order_release);
            }
            cv_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool quit_ = false;
    std::atomic<bool> done_{true};
    std::thread th_;
};

class AsyncRefill {
    using Clock = std::chrono::steady_clock;
    const Options& o;
    hero::core::FileExpertSource& src;
    hero::core::ArenaExpertSource& arena_src;
    hero::core::ExpertSource* source;
    std::vector<int32_t>& host_res;
    std::vector<float>& usage;
    std::vector<double>& heat;
    int64_t width;
    std::function<bool(int64_t, int32_t)> helper_holds;
    std::function<int(int64_t)> stage_of;
    std::function<cudaError_t()> res_upload;
    struct Transfer { int32_t layer, in, out, slot; int home; int64_t j; bool exchange; const uint8_t* from; };
    struct Home {
        hero::core::ExpertCache* cache;
        cudaStream_t stream;
        cudaEvent_t ev;
        int dev;
        bool used = false;
        bool back_due = false, in_due = false, ram_due = false;
    };
    enum class Phase { Idle, Pick, CopyBack, SwapIn, RamFence, Commit };
    Phase phase_ = Phase::Idle;
    std::vector<Transfer> transfers_;
    std::vector<float> usage_snapshot_;
    std::vector<int32_t> residency_snapshot_;
    int64_t window_ = 0, last_window_ = 0, rounds_ = 0, swapped_ = 0;
    double elapsed_ms_ = 0;
    Clock::time_point started_;
    std::atomic<bool> failed_{false};
    double pick_ms_ = 0;
    SwapBatch batch_;
    std::vector<Home> homes_;

    const bool arena_mode_;
    const int64_t capacity_;
    static int env_int(const char* name, int fallback) {
        const char* v = std::getenv(name);
        return v && *v ? std::atoi(v) : fallback;
    }
    const bool inline_pick_ = arena_mode_ && env_int("HERO_ADAPT_PICK_INLINE", 1) != 0;
    const bool wait_for_upload_ = arena_mode_ && env_int("HERO_ADAPT_ASYNC_WAIT", 1) != 0;
    const size_t batch_size_ = arena_mode_ ? (size_t) std::max(0, env_int("HERO_ADAPT_ASYNC_BATCH", 0)) : 0;

    std::function<bool(int)> stage_idle_;
    bool residency_dirty_ = false;
    std::unique_ptr<JobThread> worker_;

public:
    AsyncRefill(const Options& options, hero::core::FileExpertSource& file, hero::core::ArenaExpertSource& arena,
                hero::core::ExpertSource* experts, std::vector<int32_t>& residency, std::vector<float>& recent,
                std::vector<double>& history, int64_t experts_per_layer,
                std::function<bool(int64_t, int32_t)> excluded, std::function<int(int64_t)> locate,
                std::function<cudaError_t()> upload)
        : o(options), src(file), arena_src(arena), source(experts), host_res(residency), usage(recent),
          heat(history), width(experts_per_layer), helper_holds(std::move(excluded)), stage_of(std::move(locate)),
          res_upload(std::move(upload)), arena_mode_(source == &arena_src),
          capacity_(arena_mode_ ? o.adapt_swaps : std::min<int64_t>(o.adapt_swaps, 96)) {}

    bool supported() const {
        return !usage.empty() && (arena_mode_ || (src.complement_ready() && src.exchange_capacity() >= 2 * capacity_));
    }

    void add_home(hero::core::ExpertCache& cache, cudaStream_t stream, cudaEvent_t event, int device) {
        homes_.push_back({&cache, stream, event, device, false});
    }

    void enable() { worker_ = std::make_unique<JobThread>(); }
    void disable() { worker_.reset(); }
    bool enabled() const { return bool(worker_); }
    bool idle() const { return phase_ == Phase::Idle; }
    int64_t rounds() const { return rounds_; }
    int64_t capacity() const { return capacity_; }
    int64_t swapped() const { return swapped_; }
    void set_pipeline(std::function<bool(int)> idle) { stage_idle_ = std::move(idle); }
    void cancel_pipeline() {
        if (worker_) worker_->wait();
        stage_idle_ = nullptr;
    }
    void mark_incoming(std::vector<uint8_t>& resident) const {
        if (phase_ == Phase::SwapIn)
            for (const Transfer& w : transfers_) resident[size_t(w.layer) * width + w.in] = 1;
    }
    void report() const {
        if (!worker_) return;
        std::fprintf(stderr, "hero serve: asynchronous adaptive tier: %lld rounds, %lld experts swapped in, "
                                 "%.1f ms per round (start to flip, between windows)",
                         (long long) rounds_, (long long) swapped_, rounds_ > 0 ? elapsed_ms_ / (double) rounds_ : 0.0);
        if (arena_mode_)
            std::fprintf(stderr, " (arena, copy-in only, batch %zu, wait %d, pick %s %.2f ms/round)\n", batch_size_,
                             (int) wait_for_upload_, inline_pick_ ? "inline" : "on the job", rounds_ > 0 ? pick_ms_ / (double) rounds_ : 0.0);
        else
            std::fprintf(stderr, "\n");
    }
    void drain() {
        if (!tick(true)) {
            failed_ = true;
            if (worker_) worker_->wait();
            cudaDeviceSynchronize();
        }
    }

private:
    bool pending(bool Home::*flag) const {
        return std::any_of(homes_.begin(), homes_.end(), [flag](const Home& h) { return h.*flag; });
    }
    void record(Home& h) {
        const hero::core::OnDevice on(h.dev);
        if (cudaEventRecord(h.ev, h.stream) != cudaSuccess) failed_ = true;
        (void) cudaStreamQuery(h.stream);
        h.used = true;
    }
    void pick() {
        auto all = rank_swaps(usage_snapshot_, residency_snapshot_, width, capacity_, o.adapt_min_gain, helper_holds);
        transfers_.clear();
        for (const ExpertSwap& c : all) {
            const int32_t slot = residency_snapshot_[(size_t) c.layer * width + c.out];
            if (slot < 0) continue;

            const bool x = !arena_mode_ && src.has_resident(c.layer, c.in) && !src.has_resident(c.layer, c.out);
            transfers_.push_back({c.layer, c.in, c.out, slot, stage_of(c.layer), (int64_t) transfers_.size(), x,
                              nullptr});
        }
    }
    void copy_back(int hi) {
        Home& h = homes_[(size_t) hi];
        bool any = false;
        {
            const hero::core::OnDevice on(h.dev);
            for (const Transfer& w : transfers_) {
                if (w.home != hi || !w.exchange) continue;
                hero::core::nibble::guard_raw(w.layer, "the async adaptive tier's copy back (copy_back)");
                if (const cudaError_t e = cudaMemcpyAsync(src.exchange_buffer(w.j, w.layer), h.cache->device_slot(w.slot),
                                                          (size_t) hero::kernels::cpu::expert_layout().blob_bytes(w.layer),
                                                          cudaMemcpyDeviceToHost, h.stream); e != cudaSuccess) {
                    std::fprintf(stderr, "hero serve: adaptive tier: copy back of layer %d slot %d (CUDA%d) failed: %s\n",
                                 (int) w.layer, (int) w.slot, h.dev, cudaGetErrorString(e));
                    failed_ = true;
                }
                any = true;
            }
        }
        if (any) record(h);
    }
    const uint8_t* weights(const Transfer& w) {
        if (arena_mode_) {
            const uint8_t* b = arena_src.blob_at(w.layer, w.in);
            if (b == nullptr) {
                std::fprintf(stderr, "hero serve: adaptive tier: layer %d expert %d is not in the arena\n",
                             (int) w.layer, (int) w.in);
                failed_ = true;
            }
            return b;
        }
        if (src.pinned(w.layer, w.in))
            if (const uint8_t* b = src.resident_blob(w.layer, w.in)) return b;

        uint8_t* bb = src.exchange_buffer(capacity_ + w.j);
        if (bb == nullptr || !src.copy_blob(w.layer, w.in, bb)) {
            std::fprintf(stderr, "hero serve: adaptive tier: layer %d expert %d could not be read\n", (int) w.layer,
                         (int) w.in);
            failed_ = true;
            return nullptr;
        }
        return bb;
    }
    void upload_one(const Transfer& w, const uint8_t* b) {
        Home& h = homes_[(size_t) w.home];
        const hero::core::OnDevice on(h.dev);
        hero::core::nibble::guard_raw(w.layer, "the async adaptive tier's copy in (upload_one)");
        if (const cudaError_t e = cudaMemcpyAsync(h.cache->device_slot(w.slot), b,
                                                  (size_t) hero::kernels::cpu::expert_layout().blob_bytes(w.layer),
                                                  cudaMemcpyHostToDevice, h.stream); e != cudaSuccess) {
            std::fprintf(stderr, "hero serve: adaptive tier: copy of layer %d into slot %d (CUDA%d) failed: %s\n",
                         (int) w.layer, (int) w.slot, h.dev, cudaGetErrorString(e));
            failed_ = true;
        }
    }
    void choose_and_copy_back() {
        pick();
        for (Home& h : homes_) h.used = false;
        for (size_t hi = 0; hi < homes_.size(); ++hi) copy_back((int) hi);
    }
    void copy_batch() {
        std::vector<uint8_t> used(homes_.size(), 0);
        for (size_t i = batch_.first; i < batch_.end; ++i) {
            const Transfer& w = transfers_[i];
            if (const uint8_t* b = weights(w)) {
                upload_one(w, b);
                used[(size_t) w.home] = 1;
            }
        }
        for (size_t hi = 0; hi < homes_.size(); ++hi)
            if (used[hi]) record(homes_[hi]);
    }
    void post_batch(size_t offset) {
        batch_ = SwapBatch::select(transfers_.size(), batch_size_, offset);
        worker_->post([this] { copy_batch(); });
    }
    void stage_weights() {
        for (Transfer& w : transfers_) w.from = weights(w);
    }
    void copy_home(int hi) {
        bool any = false;
        for (const Transfer& w : transfers_)
            if (w.home == hi && w.from != nullptr) {
                upload_one(w, w.from);
                any = true;
            }
        if (any) record(homes_[(size_t) hi]);
    }
    bool ready(bool wait) {
        if (wait) worker_->wait();
        else if (!worker_->idle()) return false;
        for (Home& h : homes_)
            if (h.used) {
                const hero::core::OnDevice on(h.dev);
                if (wait) { if (cudaEventSynchronize(h.ev) != cudaSuccess) failed_ = true; }
                else if (const cudaError_t q = cudaEventQuery(h.ev); q == cudaErrorNotReady) return false;
                else if (q != cudaSuccess) failed_ = true;
            }
        return true;
    }

public:
    void service_gap(int st) {
        if (!stage_idle_ || st < 0 || st >= (int) homes_.size() || !stage_idle_(st)) return;
        Home& home = homes_[st];
        home.ram_due = false;
        if (home.back_due) {
            home.back_due = false;
            copy_back(st);
        }
        if (home.in_due && worker_->idle()) {
            home.in_due = false;
            copy_home(st);
        }
    }
private:
    void picked() {
        for (Home& h : homes_) h.used = false;
        for (const Transfer& w : transfers_)
            if (w.exchange) homes_[w.home].back_due = true;
        phase_ = Phase::CopyBack;
        for (int st = 0; st < (int) homes_.size(); ++st) service_gap(st);
    }

public:
    bool tick(bool drain, bool count = true) {
        if (!worker_) return true;
        if (!drain && count) ++window_;
        const bool pl = (bool) stage_idle_;
        if (pl)
            for (int st = 0; st < (int) homes_.size(); ++st) service_gap(st);
        for (;;) {
            if (failed_.load()) return false;
            switch (phase_) {
            case Phase::Idle:
                if (drain || window_ - last_window_ < (int64_t) o.adapt_every) return true;
                last_window_ = window_;
                ++rounds_;
                started_ = Clock::now();
                usage_snapshot_ = usage;
                residency_snapshot_ = host_res;

                for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) usage[i];
                for (float& v : usage) v *= o.adapt_decay;
                if (inline_pick_) {
                    const Clock::time_point tp0 = Clock::now();
                    pick();
                    pick_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                    for (Home& h : homes_) h.used = false;
                    phase_ = Phase::CopyBack;
                    continue;
                }
                if (pl) {
                    worker_->post([this] { pick(); });
                    phase_ = Phase::Pick;
                } else {
                    worker_->post([this] { choose_and_copy_back(); });
                    phase_ = Phase::CopyBack;
                }
                return true;
            case Phase::Pick:
                if (!worker_->idle()) {
                    if (!drain) return true;
                    worker_->wait();
                }
                picked();
                continue;
            case Phase::CopyBack: {
                if (pending(&Home::back_due)) return true;
                if (!ready(drain)) return true;
                if (failed_.load()) return false;
                size_t k = 0;
                for (size_t i = 0; i < transfers_.size(); ++i) {
                    const Transfer w = transfers_[i];
                    const size_t out = (size_t) w.layer * width + w.out;
                    if (host_res[out] != w.slot) continue;
                    if (w.exchange && !src.stage_exchange(w.layer, w.in, w.out, w.j)) {
                        std::fprintf(stderr, "hero serve: adaptive tier: stage_exchange refused layer %d in %d out %d\n",
                                     (int) w.layer, (int) w.in, (int) w.out);
                        return false;
                    }
                    host_res[out] = hero::core::kNotResident;
                    source->prefetch(w.layer, w.out);
                    transfers_[k++] = w;
                }
                transfers_.resize(k);
                if (transfers_.empty()) {
                    elapsed_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - started_).count();
                    phase_ = Phase::Idle;
                    continue;
                }
                for (Home& h : homes_) h.used = false;
                if (pl) {
                    batch_ = SwapBatch::select(transfers_.size(), 0);
                    residency_dirty_ = true;
                    for (const Transfer& w : transfers_) homes_[w.home].in_due = true;
                    worker_->post([this] { stage_weights(); });
                } else {
                    if (res_upload() != cudaSuccess) return false;
                    post_batch(0);
                }
                phase_ = Phase::SwapIn;
                if (!drain) return true;
                continue;
            }
            case Phase::SwapIn:
                if (pending(&Home::in_due)) return true;
                if (!ready(drain || wait_for_upload_)) return true;
                if (failed_.load()) return false;
                for (size_t i = batch_.first; i < batch_.end; ++i) {
                    const Transfer& w = transfers_[i];
                    host_res[(size_t) w.layer * width + w.in] = w.slot;
                    source->release(w.layer, w.in);
                }
                if (pl) residency_dirty_ = true;
                else if (res_upload() != cudaSuccess) return false;
                swapped_ += (int64_t) batch_.size();
                if (batch_.end < transfers_.size()) {
                    for (Home& h : homes_) h.used = false;
                    post_batch(batch_.end);
                    if (!drain) return true;
                    continue;
                }
                if (pl)
                    for (const Transfer& w : transfers_)
                        if (w.exchange) homes_[w.home].ram_due = true;
                phase_ = Phase::RamFence;
                continue;
            case Phase::RamFence:
                if (arena_mode_) {
                    phase_ = Phase::Commit;
                    continue;
                }
                if (pl && pending(&Home::ram_due)) return true;
                for (auto& home : homes_) home.ram_due = false;
                phase_ = Phase::Commit;
                if (src.exchange_rotation()) continue;
                worker_->post([this] { src.commit_copies(); });
                if (!drain) return true;
                continue;
            case Phase::Commit:
                if (!ready(drain)) return true;
                if (failed_.load()) return false;
                if (!arena_mode_) src.commit_flip();
                elapsed_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - started_).count();
                transfers_.clear();
                phase_ = Phase::Idle;
                continue;
            }
        }
    }

    void settle_pipeline() {
        if (!worker_ || !stage_idle_) return;
        worker_->wait();
        bool idle = true;
        for (int st = 0; st < (int) homes_.size(); ++st) idle = idle && stage_idle_(st);
        if (idle) {
            if (phase_ == Phase::Pick) picked();
            for (int st = 0; st < (int) homes_.size(); ++st) service_gap(st);
            if (residency_dirty_ && res_upload() != cudaSuccess) failed_ = true;
        } else {
            std::fprintf(stderr, "hero serve: adaptive tier: a window is still in flight after the pipelined loop\n");
            failed_ = true;
        }
        stage_idle_ = nullptr;
        residency_dirty_ = false;
    }

};

}
