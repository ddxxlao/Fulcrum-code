#pragma once

#include <cstdlib>

namespace hero::core {

struct AdaptAsyncAuto {
    int flag = -1;
    int env = -1;
    bool cuda = false;
    bool serve = false;
    bool adaptive = false;
    bool arena = false;
    bool multi_gpu = false;
    bool pipeline_windows = false;
    bool batch = false;
    bool peer = false;
    bool remote_opt = false;
    bool adapt_overlap = false;
};

inline int adapt_async_env() {
    const char* v = std::getenv("HERO_ADAPT_ASYNC");
    return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v);
}

inline bool adapt_async_self_decides(const AdaptAsyncAuto& a, const char** why_not = nullptr) {
    auto no = [&](const char* why) { if (why_not != nullptr) *why_not = why; return false; };
    if (a.flag >= 0) return no("--adapt-async was given");
    if (a.env == 0) return no("HERO_ADAPT_ASYNC=0");
    if (!a.cuda) return no("not a CUDA build");
    if (!a.serve) return no("it needs --serve");
    if (!a.adaptive) return no("the adaptive tier is off");
    if (!a.arena) return no("not the expert arena");
    if (a.multi_gpu) return no("a layer split");
    if (a.pipeline_windows) return no("--pipeline-windows");
    if (a.batch) return no("--batch slots");
    if (a.peer) return no("--peer-device");
    if (a.remote_opt) return no("--remote-expert-opt");
    if (a.adapt_overlap) return no("HERO_ADAPT_OVERLAP");
    return true;
}

class AdaptAsyncSelf {
public:
    enum class Phase { Off, Measure, Trial, Done };
    enum class Action { None, ToAsync, ToBlocking };
    struct Config {
        int warmup_windows = 64;
        int measure_windows = 64;
        int trial_windows = 64;
        int trial_skip = 4;
        double wait_frac_min = 0.05;
        double gain_min = 0.98;
    };
    AdaptAsyncSelf() = default;
    explicit AdaptAsyncSelf(const Config& c) : c_(c) {}

    void arm() { phase_ = Phase::Measure; reset_sums(); }
    Phase phase() const { return phase_; }
    bool trialing() const { return phase_ == Phase::Trial; }
    bool kept() const { return phase_ == Phase::Done && kept_; }

    Action window(double window_ms, double wait_ms, int tokens) {
        if (tokens <= 0 || !(window_ms > 0.0)) return Action::None;
        if (phase_ == Phase::Measure) {
            if (warmed_ < c_.warmup_windows) { ++warmed_; return Action::None; }
            ms_ += window_ms; wait_ += wait_ms; tok_ += tokens; ++n_;
            if (n_ < c_.measure_windows) return Action::None;
            measure_ms_per_token_ = ms_ / (double) tok_;
            wait_frac_ = ms_ > 0.0 ? wait_ / ms_ : 0.0;
            reset_sums();
            if (wait_frac_ >= c_.wait_frac_min) { phase_ = Phase::Trial; skipped_ = 0; return Action::ToAsync; }
            phase_ = Phase::Done; kept_ = false;
            return Action::None;
        }
        if (phase_ == Phase::Trial) {
            if (skipped_ < c_.trial_skip) { ++skipped_; return Action::None; }
            ms_ += window_ms; tok_ += tokens; ++n_;
            if (n_ < c_.trial_windows) return Action::None;
            trial_ms_per_token_ = ms_ / (double) tok_;
            phase_ = Phase::Done;
            kept_ = trial_ms_per_token_ * c_.gain_min <= measure_ms_per_token_;
            return kept_ ? Action::None : Action::ToBlocking;
        }
        return Action::None;
    }

    double wait_fraction() const { return wait_frac_; }
    double measure_ms_per_token() const { return measure_ms_per_token_; }
    double trial_ms_per_token() const { return trial_ms_per_token_; }

private:
    void reset_sums() { ms_ = wait_ = 0.0; tok_ = 0; n_ = 0; }
    Config c_{};
    Phase phase_ = Phase::Off;
    double ms_ = 0.0, wait_ = 0.0;
    long long tok_ = 0;
    int n_ = 0, skipped_ = 0, warmed_ = 0;
    double wait_frac_ = 0.0, measure_ms_per_token_ = 0.0, trial_ms_per_token_ = 0.0;
    bool kept_ = false;
};

}
