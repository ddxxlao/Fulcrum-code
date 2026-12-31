#pragma once

#include "hero/kernels/cpu/pool_plan.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

namespace hero::kernels::cpu {

inline bool numa_switch_off(const char* v) {
    if (v == nullptr) return false;
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s == "0" || s == "off" || s == "false" || s == "no";
}

inline int numa_cpu_node_count_at(const std::string& node_dir) {
    std::error_code ec;
    int nodes = 0;
    for (std::filesystem::directory_iterator it(node_dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() < 5 || name.compare(0, 4, "node") != 0) continue;
        if (!std::all_of(name.begin() + 4, name.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) continue;
        std::ifstream f(it->path() / "cpulist");
        std::string list;
        std::getline(f, list);
        if (list.find_first_of("0123456789") != std::string::npos) ++nodes;
    }
    return nodes;
}

enum class NumaPoolChoice {
    Unchanged,
    Off,
    Auto,
};
struct NumaPoolPick {
    NumaPoolChoice choice = NumaPoolChoice::Unchanged;
    std::string log;
};

inline NumaPoolPick pick_numa_pool(const char* pool_env, const char* split_env, int nodes) {
    const bool split_set = split_env != nullptr && *split_env != '\0';
    NumaPoolPick pick;
    if (numa_switch_off(pool_env) && (nodes >= 2 || split_set)) {
        pick.choice = NumaPoolChoice::Off;
        pick.log = "hero cpu pool: NUMA pool off (HERO_NUMA_POOL=0): " +
                   (nodes >= 2 ? std::to_string(nodes) + " NUMA nodes found" : std::string("one NUMA node")) +
                   ", the pool runs as before";
        return pick;
    }
    if (split_set || nodes < 2) return pick;
    pick.choice = NumaPoolChoice::Auto;
    return pick;
}

struct NumaSplitDecision {
    bool on = false;
    std::string why;
    int nodes[2] = {-1, -1};
    std::vector<int> slice;
    int per[2] = {0, 0};
};

inline NumaSplitDecision decide_numa_split(const std::vector<int>& thread_core, int n_workers, bool pinned, bool rotate,
                                           const std::function<int(int)>& node_of) {
    NumaSplitDecision d;
    const int threads = (int) thread_core.size();
    std::vector<int> node((size_t) threads, -1);
    if (threads < 2) {
        d.why = "the pool has " + std::to_string(threads) + " thread, the split needs 2 or more";
        return d;
    }
    if (rotate) {
        d.why = "HERO_EXCHANGE_ROTATE=1 moves experts between slots, the split needs fixed slots";
        return d;
    }
    if (!pinned) {
        d.why = "the pool's threads are not pinned";
        return d;
    }
    for (int j = 0; j < threads; ++j) {
        const int c = thread_core[(size_t) j];
        if (c < 0) {
            d.why = j < n_workers ? "worker " + std::to_string(j) + " has no core to be pinned to" : "the host thread has no core";
            return d;
        }
        if ((node[(size_t) j] = node_of(c)) < 0) {
            d.why = "CPU " + std::to_string(c) + " has no known NUMA node";
            return d;
        }
    }
    std::vector<int> nodes = node;
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    if (nodes.size() != 2) {
        d.why = "the pool's threads span " + std::to_string(nodes.size()) + " NUMA node(s), the NUMA split supports exactly 2";
        return d;
    }
    d.nodes[0] = nodes[0];
    d.nodes[1] = nodes[1];
    d.slice.assign((size_t) threads, 0);
    for (int j = 0; j < threads; ++j) {
        d.slice[(size_t) j] = node[(size_t) j] == nodes[1] ? 1 : 0;
        ++d.per[d.slice[(size_t) j]];
    }
    if (!numa_slices_balanced(d.per[0], d.per[1])) {
        d.why = "slices too unbalanced (node " + std::to_string(nodes[0]) + ": " + std::to_string(d.per[0]) + " thread" +
                (d.per[0] == 1 ? "" : "s") + ", node " + std::to_string(nodes[1]) + ": " + std::to_string(d.per[1]) + " thread" +
                (d.per[1] == 1 ? "" : "s") + ")";
        d.nodes[0] = d.nodes[1] = -1;
        d.slice.clear();
        d.per[0] = d.per[1] = 0;
        return d;
    }
    d.on = true;
    return d;
}

}
