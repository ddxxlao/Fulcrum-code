#pragma once

#include <cstdint>
#include <functional>
#include <span>

namespace fulcrum {

struct Request {
    std::span<const int64_t> prompt;
    int64_t max_new_tokens;
    int64_t context_size;
    std::span<const int64_t> stop_tokens = {};
    int64_t prefilled = 0;
};

struct Step {
    int64_t position;
    int64_t token;
    bool prompt;
    bool emit;
};

enum class Finish { Length, StopToken, Cancelled, ContextFull, InvalidRequest, BackendError };

struct Result {
    Finish finish;
    int64_t next_position;
    int64_t next_token;
    int64_t emitted;
};

using Decode = std::function<bool(const Step&, int32_t&)>;
using Emit = std::function<bool(int32_t)>;

Result generate(const Request& request, const Decode& decode, const Emit& emit);

int accepted_drafts(std::span<const int32_t> inputs, std::span<const int32_t> predictions);

struct OutputRange {
    int count;
    bool stopped;
};

OutputRange select_output(std::span<const int32_t> predictions, int64_t remaining,
                          std::span<const int64_t> stop_tokens);

}
