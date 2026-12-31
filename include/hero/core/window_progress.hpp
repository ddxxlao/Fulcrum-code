#pragma once

#include <cstdint>

namespace hero::core {

class WindowProgress {
    enum class Phase { Idle, Staged, Running, Ready };
    Phase phase_ = Phase::Idle;
    int64_t served_ = 0, total_ = 0;

public:
    bool staged() const { return phase_ == Phase::Staged; }
    bool active() const { return phase_ == Phase::Running || ready(); }
    bool ready() const { return phase_ == Phase::Ready; }
    int64_t served() const { return served_; }
    int64_t total() const { return total_; }

    bool stage() {
        if (active()) return false;
        phase_ = Phase::Staged;
        return true;
    }

    bool launch(int64_t steps) {
        if (active() || steps < 0) return false;
        served_ = 0;
        total_ = steps;
        phase_ = Phase::Running;
        return true;
    }

    bool needs_service() const { return phase_ == Phase::Running && served_ < total_; }
    bool advance() {
        if (!needs_service()) return false;
        ++served_;
        return true;
    }
    bool serve_all() {
        if (!needs_service()) return false;
        served_ = total_;
        return true;
    }

    bool complete() {
        if (phase_ != Phase::Running || served_ != total_) return false;
        phase_ = Phase::Ready;
        return true;
    }

    bool finish() {
        if (!ready()) return false;
        phase_ = Phase::Idle;
        return true;
    }
};

inline void write_commit_rows(int32_t* rows, int capacity, int64_t first, int keep) {
    rows[0] = keep;
    rows[1] = keep - 1;
    for (int t = 0; t < capacity; ++t) rows[2 + t] = t < keep ? int32_t(first + t) : -1;
}

}
