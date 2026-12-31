#pragma once

#include "hero/core/conversation_cache.hpp"
#include "hero/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

namespace hero::program {

class BatchSlot {
    enum class Phase { Empty, Partial, Cached, Decoding, Cancelling };
    Phase phase = Phase::Empty;

    static bool is_eos(int32_t y, const std::vector<int64_t>& eos) {
        return std::find(eos.begin(), eos.end(), y) != eos.end();
    }

public:
    using Clock = std::chrono::steady_clock;
    using Checkpoint = core::ConversationCheckpoint;

    int32_t x = 0;
    std::array<int32_t, kernels::kVerifyMaxT> draft{};
    bool draft_ready = false;
    int n_drafts = 1;
    int64_t p = 0;
    int64_t produced = 0, max_new = 0;
    Clock::time_point t0;
    std::vector<int32_t> ids;
    bool cvec = true;
    bool img = false;
    std::vector<Checkpoint> checks;
    bool partial_from0 = false;
    bool tainted = false;
    Checkpoint::PromptPlan partial_plan;

    bool active() const { return phase == Phase::Decoding || cancelling(); }
    bool cancelling() const { return phase == Phase::Cancelling; }
    bool partial() const { return phase == Phase::Partial; }
    bool cached() const { return phase == Phase::Cached || partial(); }

    void cancel() {
        if (active()) phase = Phase::Cancelling;
    }

    void admit(int32_t token, int64_t position, int64_t limit, const std::vector<int32_t>& prefix,
               bool control, bool images) {
        *this = BatchSlot{};
        x = token;
        p = position;
        produced = 1;
        max_new = limit;
        t0 = Clock::now();
        ids = prefix;
        cvec = control;
        img = images;
        phase = Phase::Decoding;
    }

    void park_prompt(std::vector<int32_t> prefix, bool from_start, const Checkpoint::PromptPlan* plan,
                     bool control) {
        *this = BatchSlot{};
        ids = std::move(prefix);
        partial_from0 = from_start;
        if (plan) partial_plan = *plan;
        cvec = control;
        phase = Phase::Partial;
    }

    void consume_plan() {
        if (!partial()) return;
        phase = Phase::Cached;
        partial_plan = {};
    }

    void discard_cache() {
        if (cached()) phase = Phase::Empty;
    }

    void fail() {
        phase = Phase::Empty;
        draft_ready = false;
        checks.clear();
    }

    int draft_budget(int64_t context) const {
        if (phase != Phase::Decoding) return 0;
        return int(std::max<int64_t>(0, std::min({int64_t(kernels::kVerifyMaxT - 1),
                                                 max_new - produced - 1, context - p - 2})));
    }

    int verified_prefix(const int32_t* input, const int32_t* output, int rows,
                        const std::vector<int64_t>& eos, int64_t context) const {
        if (!active() || rows <= 0) return 0;
        const int limit = std::min(rows, 1 + draft_budget(context));
        int keep = 1;
        while (keep < limit && output[keep - 1] == input[keep] && !is_eos(output[keep - 1], eos)) ++keep;
        return keep;
    }

    const char* commit(int32_t input, int32_t output, const std::vector<int64_t>& eos,
                       int64_t context, bool cache_enabled) {
        ids.push_back(input);
        ++produced;
        const char* reason = is_eos(output, eos) ? "stop" : cancelling() ? "cancel" :
                             produced >= max_new || p + 2 > context ? "length" : nullptr;
        if (reason) {
            phase = cache_enabled && !img && !tainted ? Phase::Cached : Phase::Empty;
            draft_ready = false;
        } else {
            x = output;
            ++p;
        }
        return reason;
    }
};

class BatchGroup {
    int stage = -1;

public:
    bool inflight() const { return stage >= 0; }
    bool at_stage(int k) const { return stage == k; }
    void begin() { stage = 0; }
    void advance(int64_t tick) { ++stage; since = tick; }
    void finish() { stage = -1; }

    int32_t tok[hero::kernels::kVerifyMaxT] = {};
    int64_t pos[hero::kernels::kVerifyMaxT] = {};
    int64_t since = 0;
    int S = 0;
    int active = 0;
    BatchSlot::Clock::time_point started;

    int rows[hero::kernels::kVerifyMaxT] = {};
    int hbase = 0;
};

}
