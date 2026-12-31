#pragma once

#include "hero/kernels/verify_kernels.hpp"

#include <cstdint>

namespace hero::program {

enum class DraftChain { Idle, Continue, Restart };

class PipelineWindow {
    enum class Phase { Empty, Prepared, Gated, FrontRunning, BetweenStages, FrontDone, TailRunning, Verified };
    Phase phase_ = Phase::Empty;
    int stage_ = 0;
    uint32_t committed_ = 0;

public:
    int T = 0, seq = 0;
    int64_t p = 0;
    int32_t tok[kernels::kVerifyMaxT] = {};
    float prob[kernels::kVerifyMaxT] = {};
    float p_on = 0.0f;
    bool spec = false, sfx = false;
    int sfx_match = 0;

    int stage() const { return stage_; }
    bool proposed() const { return phase_ != Phase::Empty; }
    bool ready() const { return proposed() && phase_ != Phase::Gated; }
    bool launched() const { return stage_ > 0 || front_running(); }
    bool front_running() const { return phase_ == Phase::FrontRunning; }
    bool tail_running() const { return phase_ == Phase::TailRunning; }
    bool verified() const { return phase_ == Phase::Verified; }
    bool can_start_front() const { return phase_ == Phase::Prepared || phase_ == Phase::BetweenStages; }
    bool can_start_tail() const { return phase_ == Phase::FrontDone; }

    bool prepare() {
        if (proposed() || T <= 0 || T > kernels::kVerifyMaxT) return false;
        phase_ = Phase::Prepared;
        return true;
    }

    bool gate() {
        if (phase_ != Phase::Prepared) return false;
        phase_ = Phase::Gated;
        return true;
    }

    bool start_front() {
        if (!can_start_front()) return false;
        phase_ = Phase::FrontRunning;
        return true;
    }

    bool finish_front(int stages) {
        if (!front_running() || stage_ >= stages) return false;
        phase_ = ++stage_ == stages ? Phase::FrontDone : Phase::BetweenStages;
        return true;
    }

    bool start_tail() {
        if (!can_start_tail()) return false;
        phase_ = Phase::TailRunning;
        return true;
    }

    bool finish_tail() {
        if (!tail_running()) return false;
        phase_ = Phase::Verified;
        return true;
    }

    uint32_t committed() const { return committed_; }
    bool committed(int stage) const { return stage >= 0 && stage < 32 && (committed_ & (1u << stage)) != 0; }
    bool record_commit(int stage) {
        if (stage < 0 || stage >= stage_ || stage >= 32 || committed(stage)) return false;
        committed_ |= 1u << stage;
        return true;
    }

    bool matches(const PipelineWindow& next, int accepted, int32_t output) const {
        return verified() && accepted == T - 1 && next.proposed() && next.p == p + T && next.tok[0] == output;
    }

    int diagnostic_bits() const {
        return (ready() ? 1 : 0) | (launched() ? 2 : 0) | (can_start_tail() || tail_running() || verified() ? 4 : 0) |
               (committed_ ? 8 : 0) | (tail_running() || verified() ? 16 : 0) | (verified() ? 32 : 0);
    }
};

}
