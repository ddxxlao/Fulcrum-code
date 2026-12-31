#include "fulcrum/generation.hpp"

#include <algorithm>

namespace fulcrum {

namespace {
bool is_stop(int32_t token, std::span<const int64_t> stop_tokens) {
    return std::find(stop_tokens.begin(), stop_tokens.end(), token) != stop_tokens.end();
}
}

Result generate(const Request& request, const Decode& decode, const Emit& emit) {
    const auto n = int64_t(request.prompt.size());
    if (!decode || !emit || request.max_new_tokens <= 0 || request.context_size <= 0 ||
        request.prefilled < 0 || request.prefilled >= n)
        return {Finish::InvalidRequest, 0, 0, 0};
    if (n > request.context_size)
        return {Finish::ContextFull, request.prefilled, request.prompt[request.prefilled], 0};

    int64_t pos = request.prefilled;
    int64_t token = request.prompt[pos];
    int64_t emitted = 0;
    while (pos < request.context_size) {
        const Step step{pos, token, pos < n, pos >= n - 1};
        int32_t next = 0;
        if (!decode(step, next)) return {Finish::BackendError, pos, token, emitted};
        ++pos;
        if (!step.emit) {
            token = request.prompt[pos];
            continue;
        }
        token = next;
        ++emitted;
        if (!emit(next)) return {Finish::Cancelled, pos, token, emitted};
        if (is_stop(next, request.stop_tokens)) return {Finish::StopToken, pos, token, emitted};
        if (emitted == request.max_new_tokens) return {Finish::Length, pos, token, emitted};
    }
    return {Finish::ContextFull, pos, token, emitted};
}

int accepted_drafts(std::span<const int32_t> inputs, std::span<const int32_t> predictions) {
    if (inputs.empty()) return 0;
    const auto drafts = inputs.subspan(1);
    const auto limit = std::min(drafts.size(), predictions.size());
    size_t accepted = 0;
    while (accepted < limit && drafts[accepted] == predictions[accepted]) ++accepted;
    return int(accepted);
}

OutputRange select_output(std::span<const int32_t> predictions, int64_t remaining,
                          std::span<const int64_t> stop_tokens) {
    const auto limit = std::clamp<int64_t>(remaining, 0, int64_t(predictions.size()));
    for (int i = 0; i < limit; ++i)
        if (is_stop(predictions[i], stop_tokens)) return {i + 1, true};
    return {int(limit), false};
}

}
