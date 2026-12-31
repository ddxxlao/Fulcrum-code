#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hero::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 8;
    static constexpr int kBuckets = 4;
    static constexpr int kCtxBuckets = 3;

    explicit DraftPolicy(int max_t, double margin = 0.03);

    struct Pick {
        bool lookup = false;
        int t = 1;
    };

    Pick choose(int t_mtp, int lookup_k, int match) const;

    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    void observe_committed(bool lookup, int t, int accepted, int match);

    void defer_cost(int64_t end, int t, double round_ms);

    void apply_costs(int64_t committed);

    int chain(int t_mtp, double p_mtp, int k_avail, int match) const;

    void observe_chain(int t_mtp, int k, int accepted, int match, double round_ms);
    double chain_rate(int match) const;
    double lookup_rate(int match) const;
    double cost_ms(int t) const;

    void seed_costs(const double* ms, int n, double weight, int bucket = 0);

    void set_context(long long pos);

    std::string cost_table_text() const;

    void set_robust(bool on) { robust_ = on; }

    struct ChainState {
        double q = 1.0, e = 1.0;
        double best_v = 0.0;
        int best_rows = 1;
        int kept = 0;
    };

    bool keep_draft(ChainState& st, int idx, float p, int cap) const;

    void observe_probs(const float* p, int n_window_drafts, int accepted);
    double draft_rate(double p) const;

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;
    bool stale(int t) const;

    int max_t_;
    double margin_;
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> cost_{}, cost_n_{};
    int bk_ = 0;
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};
    std::array<double, kBuckets> ok_{}, bad_{};
    std::array<double, kBuckets> cok_{}, cbad_{};
    double rounds_ = 0;
    bool robust_ = false;
    double clamp_sample(int t, double ms) const;
    static constexpr int kPBuckets = 8;
    std::array<double, kPBuckets> pa_ok_{}, pa_n_{};
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> last_{};

    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> tried_{};
    std::array<std::array<double, kMaxT + 1>, kCtxBuckets> delayed_n_{};
    struct HeldCost { int64_t end; int bucket; int t; double ms; };
    std::vector<HeldCost> held_;
};

}
