#pragma once

#include "fulcrum/native_slots.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

namespace hero::core {

struct TimelineDispatch {
    fulcrum::TimelineProfile profile{};
    int slots = std::numeric_limits<int>::max();
    bool parallel = true;
    std::unique_ptr<fulcrum::NativeSlots> lfu;
    uint8_t* bounce = nullptr;
    uint64_t step = 0;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> trace{nullptr, &std::fclose};

    const char* configure(const char* value) {
        if (!fulcrum::parse_timeline_profile(value, profile))
            return "FULCRUM_PROFILE needs positive cpu_us,gpu_us,transfer_us,cpu_parallel,gpu_parallel";
        const char* cache = std::getenv("FULCRUM_CACHE");
        if (!cache || std::strcmp(cache, "lfu") == 0) lfu = std::make_unique<fulcrum::NativeSlots>();
        else if (std::strcmp(cache, "ranked") == 0) lfu.reset();
        else return "FULCRUM_CACHE must be ranked or lfu";
        if (const char* mode = std::getenv("FULCRUM_STAGE")) {
            parallel = std::strcmp(mode, "parallel") == 0;
            if (!parallel && std::strcmp(mode, "serial") != 0)
                return "FULCRUM_STAGE must be serial or parallel";
        }
        if (const char* text = std::getenv("FULCRUM_SLOTS")) {
            const auto end = text + std::strlen(text);
            const auto parsed = std::from_chars(text, end, slots);
            if (parsed.ec != std::errc{} || parsed.ptr != end || slots < 0)
                return "FULCRUM_SLOTS needs a non-negative integer";
        }
        return nullptr;
    }

    bool open_trace(const char* path) {
        if (!path) return true;
        trace.reset(std::fopen(path, "w"));
        return trace && std::fputs("step,layer,hits,misses,transfers,expert_bytes,available_bytes,cpu_us,gpu_us,"
                                  "transfer_us,cpu_parallel,gpu_parallel,pred_cpu_us,pred_gpu_us,"
                                  "actual_cpu,actual_hits,actual_transfers,tokens,actual_cpu_us,plan_us\n", trace.get()) >= 0 &&
               std::fflush(trace.get()) == 0;
    }

    bool record(int64_t layer, int hits, int misses, uint64_t bytes, uint64_t available,
                const fulcrum::TimelineSplit& split, int cpu, int gpu_hits, int transfers,
                int64_t tokens, double actual_cpu_us, double plan_us) {
        if (layer == 0) ++step;
        if (!trace) return true;
        return std::fprintf(trace.get(), "%llu,%lld,%d,%d,%d,%llu,%llu,%.17g,%.17g,%.17g,%d,%d,%.17g,%.17g,"
                            "%d,%d,%d,%lld,%.17g,%.17g\n",
                            (unsigned long long) step, (long long) layer, hits, misses, split.transfers,
                            (unsigned long long) bytes, (unsigned long long) available, profile.cpu_us,
                            profile.gpu_us, profile.transfer_us, profile.cpu_parallel, profile.gpu_parallel,
                            split.cpu_us, split.gpu_us, cpu, gpu_hits, transfers, (long long) tokens, actual_cpu_us, plan_us) > 0 &&
               (layer != 0 || std::fflush(trace.get()) == 0);
    }
};

}
