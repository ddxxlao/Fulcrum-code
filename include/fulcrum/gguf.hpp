#pragma once

#include "fulcrum/generation.hpp"
#include "fulcrum/timeline.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace fulcrum {

struct Completion {
    int64_t prompt_tokens;
    Result result;
    std::vector<double> decode_ms;
};

struct GgufSchedule {
    TimelineProfile profile{};
    uint64_t cache_bytes = 0;
    std::string trace;
};

struct GgufEvaluation {
    std::vector<int32_t> teacher;
    std::vector<int32_t> predictions;
};

class GgufModel {
public:
    using Stream = std::function<bool(std::string_view)>;

    explicit GgufModel(const std::string& path, int gpu_layers = 0, GgufSchedule schedule = {});
    ~GgufModel();
    Completion complete(std::string_view prompt, int max_new, const Stream& stream, int threads = 4,
                        GgufEvaluation* evaluation = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
