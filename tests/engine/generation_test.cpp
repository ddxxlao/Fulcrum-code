#include "fulcrum/generation.hpp"
#include "fulcrum/native_slots.hpp"

#include <array>
#include <cstdio>
#include <vector>

using namespace fulcrum;

struct State {
    std::vector<uint32_t> kv;
    uint32_t recurrent = 0;

    int32_t advance(int32_t token, uint32_t weight) {
        recurrent = recurrent * 65537u + weight + uint32_t(token);
        kv.push_back(recurrent);
        return int32_t((recurrent >> 7) % 251);
    }
    bool operator==(const State&) const = default;
};

bool simulated_decode() {
    const int64_t prompt[]{3, 6, 9};
    const uint32_t weights[]{29, 773, 1013, 191, 3847};
    State reference;
    std::vector<State> states;
    std::vector<int32_t> expected;
    auto decode = [&](const Step& step, int32_t& next) {
        if (step.position != int64_t(reference.kv.size())) return false;
        next = reference.advance(int32_t(step.token), weights[step.token % 5]);
        states.push_back(reference);
        return true;
    };
    auto emit = [&](int32_t id) { expected.push_back(id); return true; };
    if (generate({prompt, 32, 34}, decode, emit).finish != Finish::Length || expected.size() != 32) return false;

    NativeSlots cache;
    const uint64_t sizes[]{4}, capacities[]{4, 4};
    const int32_t seed[]{0, 1, -1, -1, -1};
    cache.init(sizes, 5, seed, capacities);
    uint32_t device[]{weights[0], weights[1]};
    State committed = states[1];
    int32_t token = prompt[2];
    int used = 0, uploads = 0, host = 0, hits = 0;
    for (int round = 0; used < 32; ++round) {
        int32_t inputs[4]{token}, predictions[4];
        State candidates[4];
        State trial = committed;
        for (int i = 0; i < 4; ++i) {
            const int32_t ids[]{inputs[i] % 5};
            const auto plan = cache.plan(0, ids, 4, {100, 1, 1, 1, 1}, (round + i) % 2);
            const int slot = cache.slot(0, ids[0]);
            if (plan.split.transfers) {
                if (slot < 0 || slot >= 2) return false;
                device[slot] = weights[ids[0]];
                ++uploads;
            }
            hits += plan.hits;
            host += slot < 0;
            predictions[i] = trial.advance(inputs[i], slot < 0 ? weights[ids[0]] : device[slot]);
            candidates[i] = trial;
            if (i < 3) inputs[i + 1] = predictions[i] ^ (i == round % 4);
        }
        const int valid = 1 + accepted_drafts(inputs, predictions);
        if (valid != 1 + round % 4) return false;
        const auto out = select_output({predictions, size_t(valid)}, 32 - used, {});
        if (out.count < 1 || out.count > 32 - used) return false;
        for (int i = 0; i < out.count; ++i, ++used)
            if (predictions[i] != expected[used] || candidates[i] != states[used + 2]) return false;
        committed = candidates[out.count - 1];
        token = predictions[out.count - 1];
    }
    return committed == reference && hits && uploads && host;
}

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* name) {
        if (!ok) { std::fprintf(stderr, "FAIL %s\n", name); ++failures; }
    };
    check(simulated_decode(), "bitwise reference tokens and committed prefix on two device slots");
    const int64_t prompt[]{3, 6, 9}, stops[]{2, 11};
    Request request{prompt, 4, 6};
    std::vector<int64_t> inputs, outputs;
    auto decode = [&](const Step& step, int32_t& next) {
        inputs.push_back(step.token);
        check(step.emit == (step.position >= 2), "first sample at prompt boundary");
        check(step.prompt == (step.position < 3), "prompt phase");
        next = int32_t(step.token + 1);
        return true;
    };
    auto emit = [&](int32_t token) { outputs.push_back(token); return true; };
    auto result = generate(request, decode, emit);
    check(result.finish == Finish::Length && result.next_position == 6 && result.next_token == 13,
          "decode to context boundary");
    check(inputs == std::vector<int64_t>{3, 6, 9, 10, 11, 12}, "teacher forcing then feedback");
    check(outputs == std::vector<int64_t>{10, 11, 12, 13}, "only generation emitted");
    inputs.clear();
    outputs.clear();
    request.prefilled = 2;
    request.stop_tokens = stops;
    result = generate(request, decode, emit);
    check(result.finish == Finish::StopToken && result.emitted == 2 && result.next_position == 4,
          "early termination");
    check(inputs == std::vector<int64_t>{9, 10} && outputs == std::vector<int64_t>{10, 11},
          "prefill skipped and stop included");
    result = generate(request, decode, [](int32_t) { return false; });
    check(result.finish == Finish::Cancelled && result.emitted == 1, "stream cancellation");
    result = generate(request, [](const Step&, int32_t&) { return false; }, emit);
    check(result.finish == Finish::BackendError && result.next_position == 2 && result.emitted == 0,
          "backend error does not advance");
    request.context_size = 3;
    result = generate(request, decode, emit);
    check(result.finish == Finish::ContextFull && result.emitted == 1, "no out of bounds step");
    request.context_size = 2;
    check(generate(request, decode, emit).finish == Finish::ContextFull, "oversized prompt");
    request.prefilled = 3;
    check(generate(request, decode, emit).finish == Finish::InvalidRequest, "prefill needs a token left");
    check(generate({{}, 1, 8}, decode, emit).finish == Finish::InvalidRequest, "empty prompt");
    check(generate({prompt, 0, 8}, decode, emit).finish == Finish::InvalidRequest, "invalid length");
    const int64_t one[]{9};
    result = generate({one, 1, 1}, [](const Step& step, int32_t& next) {
        next = 5;
        return step.position == 0 && step.prompt && step.emit;
    }, emit);
    check(result.finish == Finish::Length && result.next_token == 5, "single token prompt");
    const int32_t window[]{5, 6, 7, 8}, predictions[]{6, 7, 11, 12};
    check(accepted_drafts(window, predictions) == 2, "first mismatch");
    check(accepted_drafts(window, window) == 0, "reject first draft");
    check(accepted_drafts({}, predictions) == 0, "no proposals");
    const int32_t full[]{6, 7, 8};
    check(accepted_drafts(window, full) == 3, "all drafts match");
    auto range = select_output(predictions, 4, stops);
    check(range.count == 3 && range.stopped, "stop within window");
    range = select_output(predictions, 2, stops);
    check(range.count == 2 && !range.stopped, "length before stop");
    check(select_output(predictions, -1, {}).count == 0, "exhausted budget");
    return failures != 0;
}
