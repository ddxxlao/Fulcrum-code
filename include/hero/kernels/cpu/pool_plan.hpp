#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace hero::kernels::cpu {

inline constexpr int kPoolWorkersCap = 32;

inline constexpr int kPoolReserveFrom = 16;
inline constexpr int kPoolReserve = 1;

struct PoolPlanInput {
    int logical = 0;

    std::vector<int> cores_per_package;
    double cpu_quota = 0;

    int p_cores = 0;
    int e_cores = 0;

    bool span_packages = false;
};

inline bool hybrid_cpu_is_efficiency(int cpu, long cap, long max_cap, bool pmu, const std::vector<int>& pmu_core,
                                     const std::vector<int>& pmu_atom, const std::vector<int>& pmu_lowpower) {
    auto in = [&](const std::vector<int>& v) { return std::find(v.begin(), v.end(), cpu) != v.end(); };
    if (pmu) {
        if (in(pmu_atom) || in(pmu_lowpower)) return true;
        if (in(pmu_core)) return false;
    }
    return max_cap > 0 && cap > 0 && cap * 10 < max_cap * 9;
}

struct PoolPlan {
    int workers = 1;
    int cores = 0;
    int cores_local = 0;
    int packages = 1;
    bool topology_known = true;
    const char* limit = "";
};

inline PoolPlan plan_pool_workers(const PoolPlanInput& in) {
    PoolPlan p;
    int cores = 0;
    for (int c : in.cores_per_package) cores += std::max(0, c);
    int local = in.cores_per_package.empty() ? 0 : std::max(0, in.cores_per_package.front());
    p.packages = std::max<int>(1, (int) in.cores_per_package.size());
    p.topology_known = !in.cores_per_package.empty() && cores > 0;
    if (!p.topology_known) {

        cores = in.logical >= 16 ? in.logical / 2 : in.logical;
        local = cores;
        p.packages = 1;
    }
    const bool span = in.span_packages && p.topology_known && p.packages > 1;
    if (span) local = cores;
    p.cores = cores;
    p.cores_local = local;
    p.limit = "every physical core but the host's";
    int n = std::max(1, local - 1);
    if (!p.topology_known) p.limit = "half the logical processors (the OS gave no core layout)";
    else if (span) p.limit = "every CPU socket (HERO_NUMA_SPLIT)";
    else if (p.packages > 1) p.limit = "the host's CPU socket";
    if (n >= kPoolReserveFrom) {
        n -= kPoolReserve;
        if (p.topology_known && p.packages == 1) p.limit = "physical cores, one kept free";
    }
    if (in.p_cores > 0 && in.e_cores > in.p_cores) {
        const int h = std::max(1, in.p_cores - 1 + in.e_cores / 2);
        if (h < n) {
            n = h;
            p.limit = "the performance cores and half of the efficiency cores";
        }
    }
    if (in.cpu_quota > 0.0) {
        const int q = std::max(1, (int) in.cpu_quota - 1);
        if (q < n) {
            n = q;
            p.limit = "the container's CPU quota";
        }
    }
    if (n > kPoolWorkersCap) {
        n = kPoolWorkersCap;
        p.limit = "the measured cap";
    }
    p.workers = std::max(1, n);
    return p;
}

inline std::string pool_workers_warning(int requested, const PoolPlanInput& in, const PoolPlan& plan) {
    if (requested <= 0 || requested <= plan.workers) return "";
    const std::string rec = "Recommended: --pool-workers " + std::to_string(plan.workers) +
                            " (or leave it out: the engine picks that by itself). It still runs as configured.";
    const std::string asked = std::to_string(requested) + " CPU expert workers are configured";
    if (requested + 1 > in.logical && in.logical > 0)
        return asked + ", but this process can run only " + std::to_string(in.logical) +
               " CPU threads. The extra workers spin and take time from the others. " + rec;
    if (plan.topology_known && requested + 1 > plan.cores)
        return asked + ", but this CPU has " + std::to_string(plan.cores) +
               " physical cores. Two workers on one core share its memory bandwidth and slow each other down. " + rec;
    if (plan.packages > 1 && !in.span_packages && requested + 1 > plan.cores_local)
        return asked + ", more than the " + std::to_string(plan.cores_local) +
               " cores of the CPU socket the engine's main thread runs on. Workers on the other socket read the experts " +
               "across the link and were measured slower than fewer local ones. " + rec;
    if (in.cpu_quota > 0.0 && (double) requested + 1 > in.cpu_quota)
        return asked + ", but a container limit allows about " + std::to_string((int) in.cpu_quota) +
               " CPUs. Threads beyond the limit are throttled together. " + rec;
    return asked + ", more than this CPU can use well (the speed stops rising at about " +
           std::to_string(plan.workers) + " workers and the end of each layer waits for every one). " + rec;
}

struct LogicalCpuInfo {
    int cpu = -1;
    long core = -1;
};

inline std::string format_cpu_list(const std::vector<int>& v) {
    if (v.empty()) return "none";
    auto num = [](int x) { return std::to_string(x); };
    if (v.size() >= 4) {
        const int step = v[1] - v[0];
        bool even = step != 0;
        for (size_t i = 2; even && i < v.size(); ++i) even = v[i] - v[i - 1] == step;
        if (even) return step == 1 ? num(v.front()) + "-" + num(v.back())
                                   : num(v[0]) + "," + num(v[1]) + ",...," + num(v.back());
    }
    std::string s;
    for (size_t i = 0; i < v.size() && i < 64; ++i) s += (i ? "," : "") + num(v[i]);
    if (v.size() > 64) s += ",... and " + std::to_string(v.size() - 64) + " more";
    return s;
}

inline bool parse_pool_cores(const std::string& text, std::vector<int>& out, std::string& err) {
    out.clear();
    err.clear();
    size_t i = 0;
    auto skip = [&] { while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) ++i; };
    auto number = [&](long& v) {
        skip();
        if (i >= text.size() || text[i] < '0' || text[i] > '9') return false;
        v = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            v = v * 10 + (text[i] - '0');
            if (v > 100000) return false;
            ++i;
        }
        return true;
    };
    skip();
    if (i >= text.size()) { err = "the list is empty (write it like 0,2,4,6 or 2-14:2)"; return false; }
    for (;;) {
        long lo = 0, hi = 0, step = 1;
        if (!number(lo)) { err = "'" + text + "' is not a list of logical processor numbers (write it like 0,2,4,6 or 2-14:2)"; out.clear(); return false; }
        hi = lo;
        skip();
        if (i < text.size() && text[i] == '-') {
            ++i;
            if (!number(hi) || hi < lo) { err = "'" + text + "' has a range that does not go up (write it like 2-14:2)"; out.clear(); return false; }
            skip();
            if (i < text.size() && text[i] == ':') {
                ++i;
                if (!number(step) || step < 1) { err = "'" + text + "' has a step that is not a positive number"; out.clear(); return false; }
            }
        }
        for (long c = lo; c <= hi; c += step) {
            if (std::find(out.begin(), out.end(), (int) c) == out.end()) out.push_back((int) c);
            if (out.size() > 4096) { err = "the list has more than 4096 logical processors"; out.clear(); return false; }
        }
        skip();
        if (i == text.size()) break;
        if (text[i] != ',') { err = "'" + text + "' is not a list of logical processor numbers (write it like 0,2,4,6 or 2-14:2)"; out.clear(); return false; }
        ++i;
    }
    return true;
}

struct PoolCoresCheck {
    std::vector<int> cpus;
    std::vector<std::string> warnings;
};

inline PoolCoresCheck check_pool_cores(const std::vector<int>& list, const std::vector<LogicalCpuInfo>& layout, int host_cpu) {
    PoolCoresCheck r;
    auto find = [&](int cpu) -> const LogicalCpuInfo* {
        for (const auto& l : layout)
            if (l.cpu == cpu) return &l;
        return nullptr;
    };
    std::vector<std::pair<long, int>> seen;
    std::vector<int> dropped;
    for (int c : list) {
        const LogicalCpuInfo* info = find(c);
        if (info == nullptr) { dropped.push_back(c); continue; }
        r.cpus.push_back(c);
        if (info->core < 0) continue;
        bool shared = false;
        for (const auto& s : seen)
            if (s.first == info->core) {
                r.warnings.push_back("logical processors " + std::to_string(s.second) + " and " + std::to_string(c) +
                                     " are the two hardware threads of one core: two workers on it share the core's memory "
                                     "bandwidth and slow each other down (one per physical core is the default)");
                shared = true;
                break;
            }
        if (!shared) seen.emplace_back(info->core, c);
    }
    if (!dropped.empty())
        r.warnings.push_back("left out: " + format_cpu_list(dropped) +
                             (dropped.size() == 1 ? " is not a logical processor this process may run on"
                                                  : " are not logical processors this process may run on"));
    if (host_cpu >= 0) {
        const LogicalCpuInfo* h = find(host_cpu);
        for (int c : r.cpus) {
            const LogicalCpuInfo* info = find(c);
            if (c == host_cpu) {
                r.warnings.push_back("logical processor " + std::to_string(c) + " is also the host thread's: a worker there "
                                     "competes with the thread that waits for the graphics card");
                break;
            }
            if (h != nullptr && info != nullptr && h->core >= 0 && info->core == h->core) {
                r.warnings.push_back("logical processor " + std::to_string(c) + " shares a core with the host thread's " +
                                     std::to_string(host_cpu));
                break;
            }
        }
    }
    return r;
}

inline std::string describe_worker_placement(const std::vector<int>& workers, int host_cpu,
                                             const std::vector<LogicalCpuInfo>& layout, bool list_given) {
    if (workers.empty()) return "";
    auto core_of = [&](int cpu) -> long {
        for (const auto& l : layout)
            if (l.cpu == cpu) return l.core;
        return -1;
    };
    bool known = true;
    std::vector<long> cores;
    for (int w : workers) {
        const long c = core_of(w);
        if (c < 0) known = false;
        cores.push_back(c);
    }
    const long host_core = host_cpu >= 0 ? core_of(host_cpu) : -1;
    std::string s = "CPU workers on logical processors " + format_cpu_list(workers) + " (" + std::to_string(workers.size()) +
                    (workers.size() == 1 ? " worker" : " workers");
    if (list_given) s += ", your --pool-cores list";
    if (!known) {
        s += ", the OS did not say which logical processors share a core";
    } else {
        std::vector<long> distinct = cores;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        if (distinct.size() == workers.size()) {
            s += ", one per physical core";
        } else {
            size_t doubled = 0;
            for (long d : distinct) doubled += std::count(cores.begin(), cores.end(), d) > 1;
            s += " on " + std::to_string(distinct.size()) + " physical core" + (distinct.size() == 1 ? "" : "s") +
                 "; " + std::to_string(doubled) + (doubled == 1 ? " core carries" : " cores carry") + " more than one worker (they slow each other down)";
        }
        if (host_core >= 0 && std::find(cores.begin(), cores.end(), host_core) != cores.end())
            s += "; a worker shares the host's core";
    }
    s += host_cpu >= 0 ? "; host on " + std::to_string(host_cpu) : "; host not pinned";
    return s + ")";
}

inline bool numa_slices_balanced(int a, int b) { return std::min(a, b) * 2 >= std::max(a, b); }

inline std::vector<size_t> interleave_packages(const std::vector<int>& package) {
    std::vector<int> ids;
    std::vector<std::vector<size_t>> of;
    for (size_t i = 0; i < package.size(); ++i) {
        const size_t k = (size_t) (std::find(ids.begin(), ids.end(), package[i]) - ids.begin());
        if (k == ids.size()) { ids.push_back(package[i]); of.emplace_back(); }
        of[k].push_back(i);
    }
    std::vector<size_t> order;
    for (size_t r = 0; order.size() < package.size(); ++r)
        for (const auto& v : of)
            if (r < v.size()) order.push_back(v[r]);
    return order;
}

}
