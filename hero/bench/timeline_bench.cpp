#include "fulcrum/timeline.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Case {
    int hits, misses, expected;
    uint64_t size, capacity;
    fulcrum::TimelineProfile profile;
};

fulcrum::TimelineSplit control(const Case& row) {
    const auto& p = row.profile;
    if (!p.valid() || row.hits < 0 || row.misses < 0 || !row.size)
        throw std::invalid_argument("invalid case");
    const int64_t limit = std::min<uint64_t>(row.misses, row.capacity / row.size);
    fulcrum::TimelineSplit best{0, std::numeric_limits<double>::infinity(), 0};
    for (int64_t i = 0; i <= limit; ++i) {
        auto cpu = (row.misses - i + p.cpu_parallel - 1) / p.cpu_parallel;
        auto gpu = (row.hits + i + p.gpu_parallel - 1) / p.gpu_parallel;
        fulcrum::TimelineSplit choice{int(i), cpu * p.cpu_us, i * p.transfer_us + gpu * p.gpu_us};
        if (choice.makespan() < best.makespan()) best = choice;
    }
    if (!std::isfinite(best.makespan())) throw std::overflow_error("timeline cost overflow");
    return best;
}

fulcrum::TimelineSplit engine(const Case& row) {
    return fulcrum::timeline_split(row.profile, row.hits, row.misses, row.size, row.capacity);
}

template<auto split>
double measure(const std::vector<Case>& cases, size_t repeats, double& checksum) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    double value = 0;
    for (size_t i = 0; i < repeats; ++i) {
        for (const auto& row : cases) {
            const auto result = split(row);
            value += result.transfers + result.cpu_us + result.gpu_us;
        }
    }
    checksum = value;
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count() / (cases.size() * repeats);
}

}

int main() {
    std::vector<Case> cases;
    std::string line;
    if (!std::getline(std::cin, line) || !line.starts_with("step,layer,hits,misses,transfers,expert_bytes,available_bytes,cpu_us,gpu_us,transfer_us,cpu_parallel,gpu_parallel,")) return 1;
    while (std::getline(std::cin, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream values(line);
        Case c{};
        auto& p = c.profile;
        uint64_t step, layer;
        if (!(values >> step >> layer >> c.hits >> c.misses >> c.expected >> c.size >> c.capacity >>
              p.cpu_us >> p.gpu_us >> p.transfer_us >> p.cpu_parallel >> p.gpu_parallel)
            || c.hits < 0 || c.hits > 128 || c.misses < 0 || c.misses > 128 || !p.valid() || !c.size) return 2;
        const auto a = control(c), b = engine(c);
        if (a.transfers != c.expected || b.transfers != c.expected || a.cpu_us != b.cpu_us || a.gpu_us != b.gpu_us) return 3;
        cases.push_back(c);
    }
    if (cases.empty()) return 4;
    const size_t repeats = 1000000 / cases.size() + 1;
    std::array<double, 11> original{}, current{};
    double x, y;
    for (size_t i = 0; i < original.size(); ++i) {
        if (i % 2) current[i] = measure<engine>(cases, repeats, y);
        original[i] = measure<control>(cases, repeats, x);
        if (!(i % 2)) current[i] = measure<engine>(cases, repeats, y);
        if (x != y) return 5;
    }
    std::sort(original.begin(), original.end());
    std::sort(current.begin(), current.end());
    std::printf("rows=%zu trials=%zu general_ns=%.3f engine_ns=%.3f checksum=%.6g\n",
                cases.size(), current.size(), original[5], current[5], x);
}
