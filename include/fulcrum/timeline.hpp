#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace fulcrum {

struct TimelineProfile {
    double cpu_us, gpu_us, transfer_us;
    int cpu_parallel, gpu_parallel;

    bool valid() const {
        return cpu_parallel > 0 && gpu_parallel > 0 && cpu_us > 0 && gpu_us > 0 && transfer_us > 0 &&
               std::isfinite(cpu_us) && std::isfinite(gpu_us) && std::isfinite(transfer_us);
    }
};

inline bool parse_timeline_profile(const char* text, TimelineProfile& out) {
    if (!text || !*text) return false;
    std::string_view input(text);
    auto read = [&](auto& field, bool last = false) {
        const auto end = input.data() + input.size();
        const auto parsed = std::from_chars(input.data(), end, field);
        if (parsed.ec != std::errc{}) return false;
        if (last) return parsed.ptr == end;
        if (parsed.ptr == end || *parsed.ptr != ',') return false;
        input.remove_prefix(size_t(parsed.ptr - input.data()) + 1);
        return true;
    };
    TimelineProfile p{};
    if (!read(p.cpu_us) || !read(p.gpu_us) || !read(p.transfer_us) ||
        !read(p.cpu_parallel) || !read(p.gpu_parallel, true) || !p.valid()) return false;
    out = p;
    return true;
}

struct TimelineSplit {
    int transfers;
    double cpu_us, gpu_us;
    double makespan() const { return std::max(cpu_us, gpu_us); }
};

inline TimelineSplit timeline_split(const TimelineProfile& p, int hits, int misses,
                                    uint64_t expert_bytes, uint64_t available_bytes) {
    if (!p.valid() || hits < 0 || misses < 0 || !expert_bytes)
        throw std::invalid_argument("invalid expert placement parameters");
    const int64_t limit = std::min<uint64_t>(misses, available_bytes / expert_bytes);
    TimelineSplit best{0, std::numeric_limits<double>::infinity(), 0};
    const auto search = [&](int64_t cpu_width, int64_t gpu_width) {
        for (int64_t i = 0; i <= limit; ++i) {
            const auto cpu_batches = (misses - i + cpu_width - 1) / cpu_width;
            const auto gpu_batches = (hits + i + gpu_width - 1) / gpu_width;
            const TimelineSplit candidate{int(i), cpu_batches * p.cpu_us, i * p.transfer_us + gpu_batches * p.gpu_us};
            if (candidate.makespan() < best.makespan()) best = candidate;
        }
    };
    if (p.cpu_parallel == 1 && p.gpu_parallel == 1) search(1, 1);
    else search(p.cpu_parallel, p.gpu_parallel);
    if (!std::isfinite(best.makespan())) throw std::overflow_error("timeline cost overflow");
    return best;
}

}
