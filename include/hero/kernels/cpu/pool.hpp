#pragma once

#include "hero/kernels/cpu/expert.hpp"
#include "hero/kernels/cpu/native_expert.hpp"
#include "hero/kernels/cpu/pool_plan.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hero::kernels::cpu {

struct ExpertJob {
    const uint8_t* blob = nullptr;
    const ActQ* act = nullptr;
    float* out = nullptr;
    float weight = 1.0f;
    int slot = -1;
};

struct ExpertJobMulti {
    const uint8_t* blob = nullptr;
    int nt = 0;
    const ActQ* act[MAXT] = {};
    float* out[MAXT] = {};

    const void* nact[MAXT] = {};

    const NativeFmt* fmt = nullptr;
};

enum class PoolAffinity {
    Auto,
    PCores,
    All,
};

struct CpuTopology {
    bool is_hybrid = false;
    int p_cores = 0;
    int p_threads = 0;
    int e_cores = 0;
    std::vector<int> worker_cores;
    int host_core = -1;
    int host_sibling = -1;

    std::vector<int> worker_package;
    int host_package = -1;
    int logical = 0;
    bool layout_known = true;
    double cpu_quota = 0;
};

PoolPlanInput pool_plan_input(const CpuTopology& topo);

double container_cpu_quota();

enum class HostCore { First, Last, Sibling };
void set_host_core(HostCore where);
HostCore host_core_setting();

void set_pool_cores(const std::vector<int>& cpus);
const std::vector<int>& pool_cores_setting();

std::vector<LogicalCpuInfo> logical_cpu_layout();

CpuTopology detect_cpu_topology(bool skip_first, PoolAffinity affinity = PoolAffinity::All);

int planned_host_core(PoolAffinity affinity = PoolAffinity::All);

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity = PoolAffinity::All);

struct ThreadAffinity {
#if defined(_WIN32)
    std::vector<unsigned long> cpu_sets;
#else
    std::vector<unsigned long> mask;
#endif
    bool valid = false;
};

ThreadAffinity pin_current_thread(int core);
void restore_thread_affinity(const ThreadAffinity& previous);

struct NumaSplitPlan {
    bool on = false;
    bool test = false;
    int nodes[2] = {-1, -1};
    std::vector<int> cores[2];
    std::string why;
};

const NumaSplitPlan& active_numa_split();

class ExpertPool {
public:

    explicit ExpertPool(int n_workers = 0, bool pin = true, bool host_works = true,
                        PoolAffinity affinity = PoolAffinity::All, int tasks = 0);

    static constexpr int kMaxTasks = 4096;

    void diag(std::FILE* f) const;
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    int workers() const { return n_; }

    const char* plan_limit() const { return plan_limit_; }

    bool explicit_cores() const { return explicit_cores_; }

    std::string placement_line() const;
    int plan_cores() const { return plan_cores_; }
    int plan_logical() const { return plan_logical_; }

    int numa_slices() const { return numa_n_; }

    double numa_slice_ms(int s) const { return s >= 0 && s < numa_n_ ? slice_ms_[s] : 0.0; }

    bool host_works() const { return host_works_; }

    bool is_hybrid() const { return topo_.is_hybrid; }

    const std::vector<int>& worker_cores() const { return topo_.worker_cores; }
    int p_cores() const { return topo_.p_cores; }
    int p_threads() const { return topo_.p_threads; }
    int e_cores() const { return topo_.e_cores; }
    PoolAffinity affinity() const { return affinity_; }

    void run(ExpertJob* jobs, int n);

    struct Copy {
        uint8_t* dst;
        const uint8_t* src;
        size_t bytes;
    };

    void stage(const Copy* copies, int n);

    void run_split(ExpertJob* jobs, int n);
    static constexpr int kMaxSplit = 16;

    void run_split_multi(ExpertJobMulti* jobs, int n);

    void run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n,
                                NativeArithmetic arithmetic = NativeArithmetic::Default);
    static constexpr int kMaxSplitMulti = 96;

    double ms_multi_gu = 0, ms_multi_q = 0, ms_multi_down = 0;
    int64_t multi_bytes = 0;

    long long pauses() const { return 0; }

    void phase_ms(double& wait_park, double& drain, double& repark) const {
        wait_park = ms_wait_park_;
        drain = ms_drain_;
        repark = ms_repark_;
    }

    static constexpr std::chrono::milliseconds kSpinBeforeSleep{20};

    static constexpr std::chrono::seconds kStall{60};

private:
    int phase_tasks(int64_t rows) const;
    int tasks_ = 0;
    void worker(int id);
    void drain(int id, ExpertScratch& scratch, uint32_t epoch);
    void run_phase(int mode, int n_tasks);

    int claim(uint32_t epoch);

    uint32_t begin_batch(int n);

    void wait_parked(const char* what);
    void wait_done(int n);

    void publish();

    int n_ = 0;
    bool explicit_cores_ = false;
    bool pinned_ = true;
    std::vector<LogicalCpuInfo> layout_;
    const char* plan_limit_ = "";
    int plan_cores_ = 0;
    int plan_logical_ = 0;
    bool host_works_ = true;
    ExpertJob* jobs_ = nullptr;
    int njobs_ = 0;

    ExpertScratch host_scratch_;

    double ms_wait_park_ = 0.0;
    double ms_drain_ = 0.0;
    double ms_repark_ = 0.0;

    static constexpr int32_t kParked = -1, kSleeping = -2, kBetween = -3, kIdle = -10, kWaitParked = -11,
                             kWaitDone = -12;
    std::unique_ptr<std::atomic<int32_t>[]> wstate_;
    std::atomic<int32_t> hstate_{kIdle};
    std::atomic<int64_t> hstate_ms_{0};
    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint32_t> done_{0};
    alignas(64) std::atomic<uint32_t> parked_{0};
    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<bool> stop_{false};

    alignas(64) std::atomic<uint32_t> sleepers_{0};
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    std::chrono::microseconds spin_before_sleep_{kSpinBeforeSleep};
    std::vector<std::thread> threads_;
    std::vector<ExpertScratch> scratch_;

    int mode_ = 0;
    static constexpr int stage_mode = -1;
    const Copy* copies_ = nullptr;
    int parts_a_ = 1, parts_b_ = 1;
    struct SplitBuf {
        alignas(64) float ff[FF];
        ActQ a2;
    };
    std::vector<SplitBuf> split_;

    ExpertJobMulti* mjobs_ = nullptr;
    int64_t mrows_ = 0;
    int mtasks_ = 1;
    struct SplitBufMulti {
        alignas(64) float ff[MAXT][FF];
        ActQ a2[MAXT];
        alignas(64) uint8_t hq[MAXT][kNativeHBytes];
    };
    const NativeFmt* nfmt_ = nullptr;
    NativeArithmetic narithmetic_ = NativeArithmetic::Default;
    std::vector<SplitBufMulti> split_multi_;

    struct NodeSync {
        alignas(64) std::atomic<uint64_t> head{0};
        alignas(64) std::atomic<uint32_t> done{0};
        alignas(64) std::atomic<uint32_t> parked{0};
        alignas(64) std::atomic<int64_t> drained_ns{0};

        alignas(64) int base = 0;
        int tasks = 0;
        int h = 0;
        int row0 = 0;
        int64_t rows = 0;
    };

    std::unique_ptr<NodeSync[]> nsync_;
    int numa_n_ = 0;
    std::vector<int> wslice_;
    int hslice_ = 0;
    std::vector<int> slice_threads_;
    int64_t pub_ns_ = 0;
    double slice_ms_[2] = {0.0, 0.0};
    bool numa_phase() const { return numa_n_ > 0 && mode_ >= 5; }

    int claim_slice(uint32_t epoch, int slice);
    std::atomic<uint32_t>& parked_of(int id) { return numa_n_ > 0 ? nsync_[(size_t) wslice_[(size_t) id]].parked : parked_; }
    uint32_t parked_count() const;

    int numa_plan_phase(int per, int nb);

    std::string numa_counters() const;
    PoolAffinity affinity_ = PoolAffinity::All;
    CpuTopology topo_;
};

}
