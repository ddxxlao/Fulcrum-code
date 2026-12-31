#pragma once

#include "hero/core/gated_proposal.hpp"
#include "hero/core/mtp.hpp"
#include "hero/spec/draft_policy.hpp"
#include "hero/spec/draft_source.hpp"
#include "hero/spec/suffix_drafter.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace hero::program {

inline int chain_tail(const hero::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

inline void extra_sources_reset() {
    for (auto& src : hero::spec::extra_draft_sources()) src->reset();
}
inline void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : hero::spec::extra_draft_sources()) src->append(t, n);
}

inline bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                                  int window, double min_p) {
    const char* why = nullptr;
#if defined(HERO_GPU_METAL)
    why = "the Metal engine has no gated verifier";
#endif
    if (why == nullptr && !serial_single_device) why = "it needs serial decode on one device";
    if (why == nullptr && (lookup_chain != 0 || adapt_swaps != 0 || pcie_share))
        why = "it needs --lookup-chain 0, --adapt-swaps 0 and --pcie-frac 0";
    if (why == nullptr && own_window_rule) why = "HERO_SPEC_COST, HERO_SPEC_T_CYCLE, DFlash2 and --spec-corrupt change the window by their own rule";
    if (why == nullptr && window > hero::core::gated::kRows) why = "the window is wider than 8 rows";
    if (why == nullptr && (!std::isfinite(min_p) || min_p < 0.0)) why = "--spec-min-p must be a finite number >= 0";
    if (why == nullptr) return true;
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "hero: HERO_SPEC_PROB=1 keeps the older acceptance rule in this run (%s). That rule's output "
                             "distribution is off when the confidence gate fails; HERO_SPEC_PROB_GATE=top is exact here.\n", why);
    }
    return false;
}

class GatedDraftLimit {
public:
    GatedDraftLimit(hero::core::MtpDrafter& mtp, bool active, int configured_mtp,
                    int64_t next_target_pos, int64_t context_end)
        : mtp_(mtp), active_(active), configured_(configured_mtp - 1) {
        if (active_) {
            const int64_t room = std::max<int64_t>(0, context_end - next_target_pos);
            mtp_.set_max_drafts((int) std::min<int64_t>(configured_, std::max<int64_t>(0, room - 1)));
        }
    }
    ~GatedDraftLimit() { if (active_) mtp_.set_max_drafts(configured_); }
    GatedDraftLimit(const GatedDraftLimit&) = delete;
    GatedDraftLimit& operator=(const GatedDraftLimit&) = delete;
private:
    hero::core::MtpDrafter& mtp_;
    bool active_;
    int configured_;
};

inline bool prepare_gated_window(hero::core::gated::Packet& packet,
                                 const hero::core::MtpDrafter::DraftResult& generation,
                                 hero::spec::SuffixDrafter& suffix, const hero::spec::DraftPolicy& policy,
                                 bool suffix_enabled, bool initial, int room, int configured_mtp,
                                 int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                                 const float* scores, int32_t* suffix_tokens, int& match, std::string& err) {
    if (room < 1 || generation.budget < 0 || generation.generated < 0 ||
        generation.generated > generation.budget || generation.budget >= room) {
        err = "gated proposal: invalid context room or producer result";
        return false;
    }
    hero::core::gated::RootChoice root;
    match = 0;
    if (suffix_enabled && !initial && room > 1) {
        const int k = suffix.propose(room - 1, suffix_tokens);
        match = suffix.last_match();
        if (k > 0) {

            const auto pick = policy.choose(std::min(configured_mtp, room), k, match);
            root.eligible = pick.lookup;
            root.rescue_id = suffix_tokens[0];
            root.window = pick.t;
        }
    }
    if (!hero::core::gated::make_packet(packet, q, drafts, scores, generation.generated, generation.budget,
                                         room, vocab, threshold, initial, root)) {
        err = std::string("gated proposal: ") + packet.error;
        return false;
    }
    return true;
}

}
