#pragma once

#include "hero/program/split_rules.hpp"
#include "hero/program/prefill_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace hero::program::placement {

struct PromptBudget {
    int64_t max_slot_bytes;
    int64_t lend_percent;
    bool automatic;
    int64_t chunk;
};

struct PartStat {
    int64_t lb, le;
    int64_t used;
    int64_t cnt;
    int64_t cap;
};

template<class ChunkBytes>
bool can_start_prompt(const std::vector<PartStat>& parts, const std::vector<int>& devices,
                      const PromptBudget& budget, const ChunkBytes& chunk_bytes) {
    const int ns = (int) parts.size();

    auto slots_est_of = [&](int i, uint64_t cn) -> int64_t {
        if (parts[i].cnt <= 0) return -1;
        const uint64_t avg = (parts[i].used > 0)
            ? (uint64_t) parts[i].used / (uint64_t) parts[i].cnt : (uint64_t) budget.max_slot_bytes;
        return (int64_t) ((cn + avg - 1) / avg);
    };
    auto fit_one = [&](int i, int64_t c, bool cap) -> bool {
        const int64_t k = slots_est_of(i, chunk_bytes(parts[i].lb, c));
        if (k <= 0 || k + 128 > parts[i].cnt) return false;
        return !(cap && k * 100 > budget.lend_percent * parts[i].cnt);
    };
    auto all_fit = [&](int64_t c, bool cap) -> bool {
        for (int i = 0; i < ns; ++i) if (!fit_one(i, c, cap)) return false;
        return true;
    };

    int64_t chunk = 0;
    if (budget.automatic) {
        chunk = prefill_plan::biggest_chunk(8192, [&](int64_t c) { return all_fit(c, true); });
    } else {
        for (int64_t c = budget.chunk; c >= 256; c /= 2) if (all_fit(c, false)) { chunk = c; break; }
    }
    auto room_mib = [&](int i) -> int64_t { return (int64_t) ((parts[i].cap - parts[i].used) >> 20); };
    static const bool gate_dbg = std::getenv("HERO_LAYER_SPLIT_GATE") != nullptr;
    if (gate_dbg) {
        std::fprintf(stderr, "gate: K=%lld chunk=%lld", (long long) (ns == 2 ? parts[1].lb : 0), (long long) chunk);
        for (int i = 0; i < ns; ++i) {
            const uint64_t cn = chunk_bytes(parts[i].lb, chunk > 0 ? chunk : 256);
            std::fprintf(stderr, " | CUDA%d lb=%lld cnt=%lld used=%lldMiB cap=%lldMiB room=%lldMiB need=%lldMiB slots=%lld",
                         devices[(size_t) i], (long long) parts[i].lb,
                         (long long) parts[i].cnt, (long long) (parts[i].used >> 20),
                         (long long) (parts[i].cap >> 20), (long long) room_mib(i),
                         (long long) (cn >> 20), (long long) slots_est_of(i, cn));
        }
        std::fprintf(stderr, "\n");
    }
    if (chunk == 0) {
        for (int i = 0; i < ns; ++i)
            if (room_mib(i) < (int64_t) (chunk_bytes(parts[i].lb, 256) >> 20) + 1536) return false;
        return true;
    }
    for (int i = 0; i < ns; ++i) {
        const uint64_t cn = chunk_bytes(parts[i].lb, chunk);
        const int64_t k = slots_est_of(i, cn);
        const bool lends = k > 0 && k + 128 <= parts[i].cnt && k * 100 <= budget.lend_percent * parts[i].cnt;
        if (lends) continue;
        if (room_mib(i) >= (int64_t) (cn >> 20) + 1536) continue;
        return false;
    }
    return true;
}

inline std::vector<double> rank_weights(size_t n_ranked, int ns, double& total_mass) {
    const double cover_b = std::getenv("HERO_SPLIT_COVER_B") ? std::atof(std::getenv("HERO_SPLIT_COVER_B")) : 3.0;
    std::vector<double> mass(n_ranked);
    total_mass = 0;

    const bool coverage_curve = ns >= 4 || std::getenv("HERO_SPLIT_COVER_B") != nullptr;
    for (size_t r = 0; r < n_ranked; ++r) {
        if (!coverage_curve) {
            total_mass += (mass[r] = std::pow((double) r + 1.0, -1.2));
            continue;
        }
        const double hi = std::pow(1.0 - (double) r / (double) n_ranked, cover_b);
        const double lo = std::pow(1.0 - (double) (r + 1) / (double) n_ranked, cover_b);
        total_mass += (mass[r] = hi - lo);
    }
    return mass;
}

struct Candidate {
    std::vector<int64_t> cuts;
    double ms = 1e30;
    double slowest = 1e30;
    double mass = 0;
    int64_t held = 0;

    bool improves(double time, double stage) const {
        constexpr double eps = 1e-6;
        return time < ms - eps || (time <= ms + eps && stage < slowest - eps);
    }
};

struct Estimate {
    std::vector<PartStat> parts;
    double ms = 0;
    double mass = 0;
    int64_t held = 0;
};

template<class StageRoom, class SlotCost>
Estimate estimate(const std::vector<int64_t>& cuts, int64_t layers,
                  const std::vector<double>& layer_ms, const std::vector<double>& link_scale,
                  const std::vector<std::pair<int32_t, int32_t>>& profile,
                  const std::vector<double>& weights, double total, double miss_ms,
                  const StageRoom& room, const SlotCost& cost) {
    Estimate result;
    const size_t count = cuts.size() + 1;
    result.parts.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int64_t lb = i == 0 ? 0 : cuts[i - 1];
        const int64_t le = i < cuts.size() ? cuts[i] : layers;
        result.parts.push_back({lb, le, 0, 0, room(int(i), lb, le)});
    }
    std::vector<double> demand(count), covered(count);
    std::vector<bool> full(count);
    for (size_t r = 0; r < profile.size(); ++r) {
        const int64_t l = profile[r].first;
        size_t st = 0;
        while (st < cuts.size() && l >= cuts[st]) ++st;
        demand[st] += weights[r];
        if (full[st]) continue;
        auto& part = result.parts[st];
        const int64_t bytes = cost(l);
        if (part.used + bytes > part.cap) {
            full[st] = true;
            continue;
        }
        part.used += bytes;
        ++part.cnt;
        result.mass += weights[r];
        covered[st] += weights[r];
        ++result.held;
    }
    const double denom = std::max(total, 1e-9);
    result.mass /= denom;
    for (size_t i = 0; i < count; ++i)
        result.ms += miss_ms * link_scale[i] * std::max(0.0, demand[i] - covered[i]) / denom;
    for (size_t i = 0; i < count; ++i)
        result.ms += (result.parts[i].le - result.parts[i].lb) * layer_ms[i];
    return result;
}

template<class StageRoom, class SlotCost, class ChunkBytes>
std::vector<int64_t> choose_cuts(int64_t layers, const std::vector<int>& devices,
                                 const std::vector<double>& layer_ms, const std::vector<double>& link_scale,
                                 const std::vector<std::pair<int32_t, int32_t>>& profile,
                                 const PromptBudget& budget, const StageRoom& stage_left,
                                 const SlotCost& cost, const ChunkBytes& chunk_bytes) {
    const int ns = (int) devices.size();
    if (ns < 2 || layers <= ns || layer_ms.size() != devices.size() || link_scale.size() != devices.size()) return {};
    double total_mass = 0;
    const auto mass = rank_weights(profile.size(), ns, total_mass);
    const auto can_start = [&](const std::vector<PartStat>& parts) {
        return can_start_prompt(parts, devices, budget, chunk_bytes);
    };
    const double miss_ms = std::getenv("HERO_SPLIT_MISS_MS") ? std::atof(std::getenv("HERO_SPLIT_MISS_MS")) : 190.0;
    auto predict = [&](const std::vector<int64_t>& cuts) {
        return estimate(cuts, layers, layer_ms, link_scale, profile, mass, total_mass, miss_ms, stage_left, cost);
    };
    Candidate best;
    std::vector<int64_t> at((size_t) ns - 1);
    int64_t tried = 0;
    auto stage_max = [&](const std::vector<int64_t>& cuts) {
        double m = 0;
        for (int i = 0; i < ns; ++i) {
            const int64_t lb = i == 0 ? 0 : cuts[(size_t) i - 1], le = i + 1 < ns ? cuts[(size_t) i] : layers;
            m = std::max(m, (double) (le - lb) * layer_ms[(size_t) i]);
        }
        return m;
    };
    bool gate_on = true;
    int64_t min_stage_layers = 1;
    std::vector<int64_t> stage_floors;

    std::vector<std::pair<double, std::vector<int64_t>>> priced;
    auto consider = [&]() {
        if (min_stage_layers > 1 && split_rules::smallest_stage(at, layers) < min_stage_layers)
            return;
        if (!stage_floors.empty() && split_rules::below_floors(at, layers, stage_floors))
            return;
        const Estimate price = predict(at);
        ++tried;
        if (ns <= 3) priced.emplace_back(price.ms, at);
        const double mx = stage_max(at);
        if (!best.improves(price.ms, mx) || (gate_on && !can_start(price.parts))) return;
        best = {at, std::min(price.ms, best.ms), mx, price.mass, price.held};
    };
    const int64_t L = layers;

    auto proportional = [&]() {
        double total = 0;
        for (const double c : layer_ms) total += 1.0 / c;
        double acc = 0;
        for (int i = 0; i + 1 < ns; ++i) {
            acc += 1.0 / layer_ms[(size_t) i];
            at[(size_t) i] = std::clamp<int64_t>((int64_t) std::llround(acc / total * (double) L),
                                                 i == 0 ? 2 : at[(size_t) i - 1] + 1, L - (ns - 1 - i));
        }
        consider();
    };
    auto search = [&]() {
        priced.clear();
        if (ns == 2) {
            for (int64_t k = 2; k < L; ++k) { at[0] = k; consider(); }

            if (best.cuts.empty()) proportional();
        } else if (ns == 3) {
            for (int64_t k1 = 2; k1 + 1 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 < L; ++k2) { at[0] = k1; at[1] = k2; consider(); }
            if (best.cuts.empty()) proportional();
        } else if (ns == 4) {

            const size_t stride = (size_t) L + 1;
            std::vector<double> held_mass_at((size_t) ns * (size_t) L * stride, -1.0);
            std::vector<int64_t> held_at(held_mass_at.size(), 0);
            std::vector<int64_t> used_at(held_mass_at.size(), 0);
            auto range_hold = [&](int i, int64_t lb, int64_t le) -> size_t {
                const size_t key = ((size_t) i * (size_t) L + (size_t) lb) * stride + (size_t) le;
                if (held_mass_at[key] < 0.0) {

                    const int64_t room = stage_left(i, lb, le);
                    double hm = 0;
                    int64_t used = 0, cnt = 0;
                    for (size_t r = 0; r < profile.size(); ++r) {
                        const int64_t l = profile[r].first;
                        if (l < lb || l >= le) continue;
                        if (used + cost(l) > room) break;
                        used += cost(l);
                        hm += mass[r];
                        ++cnt;
                    }
                    held_mass_at[key] = hm;
                    held_at[key] = cnt;
                    used_at[key] = used;
                }
                return key;
            };
            const double denom = std::max(total_mass, 1e-9);
            for (int64_t k1 = 2; k1 + 2 < L; ++k1)
                for (int64_t k2 = k1 + 1; k2 + 1 < L; ++k2)
                    for (int64_t k3 = k2 + 1; k3 < L; ++k3) {
                        const size_t a = range_hold(0, 0, k1), b = range_hold(1, k1, k2);
                        const size_t c = range_hold(2, k2, k3), d = range_hold(3, k3, L);
                        const double hm = held_mass_at[a] + held_mass_at[b] + held_mass_at[c] + held_mass_at[d];
                        const double ms = miss_ms * (1.0 - hm / denom) +
                                          (double) k1 * layer_ms[0] + (double) (k2 - k1) * layer_ms[1] +
                                          (double) (k3 - k2) * layer_ms[2] + (double) (L - k3) * layer_ms[3];
                        if (min_stage_layers > 1 &&
                            split_rules::smallest_stage({k1, k2, k3}, L) < min_stage_layers) continue;
                        if (!stage_floors.empty() && split_rules::below_floors({k1, k2, k3}, L, stage_floors)) continue;
                        ++tried;
                        const double mx = stage_max({k1, k2, k3});
                        if (!best.improves(ms, mx)) continue;
                        if (gate_on) {
                            const int64_t lbs[4] = {0, k1, k2, k3};
                            const int64_t les[4] = {k1, k2, k3, L};
                            std::vector<PartStat> parts((size_t) ns);
                            for (int i = 0; i < ns; ++i) {
                                const size_t key = i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
                                parts[i].lb = lbs[i];
                                parts[i].le = les[i];
                                parts[i].used = used_at[key];
                                parts[i].cnt = held_at[key];
                                parts[i].cap = stage_left(i, lbs[i], les[i]);
                            }
                            if (!can_start(parts)) continue;
                        }
                        best = {{k1, k2, k3}, std::min(ms, best.ms), mx, hm / denom,
                                held_at[a] + held_at[b] + held_at[c] + held_at[d]};
                    }

            if (best.cuts.empty()) proportional();
        } else {
            proportional();
        }
    };
    search();

    if (!best.cuts.empty() && split_rules::restriction_possible(layers, ns) &&
        split_rules::has_tiny_stage(best.cuts, layers)) {
        const Candidate first = best;
        auto fmt = [](const std::vector<int64_t>& v) {
            std::string s;
            for (const int64_t k : v) s += (s.empty() ? "" : ",") + std::to_string(k);
            return s;
        };

        bool share_pick = false;
        if (ns == 2) {
            std::vector<int64_t> rooms((size_t) ns);
            for (int i = 0; i < ns; ++i)
                rooms[(size_t) i] = stage_left(i, layers * i / ns, layers * (i + 1) / ns);
            const std::vector<int64_t> floors = split_rules::share_floors(rooms, layers);
            if (split_rules::floors_exceed_minimum(floors)) {
                best = {};
                stage_floors = floors;
                search();
                stage_floors.clear();
                share_pick = !best.cuts.empty();
                if (share_pick)
                    std::fprintf(stderr, "hero generate: layer split auto: K=%s would give a stage fewer than %lld layers "
                                         "(a tiny expert cache there clamps the prompt chunk of every card, #1616) and "
                                         "leave that card idle; chose K=%s instead, which gives each card at least its "
                                         "share of the layers by its room for experts (%.1f ms per decode window, not %.1f; "
                                         "--layer-split N sets it by hand, #2644)\n", fmt(first.cuts).c_str(),
                                 (long long) split_rules::kMinStageLayers, fmt(best.cuts).c_str(), best.ms,
                                 first.ms);
            }
        }
        if (!share_pick) {
            best = {};
            min_stage_layers = split_rules::kMinStageLayers;
            search();
            min_stage_layers = 1;
            if (best.cuts.empty()) {
                best = first;
                std::fprintf(stderr, "hero generate: layer split auto: K=%s gives a stage fewer than %lld layers (a "
                                     "tiny expert cache clamps the prompt chunk, #1616), but no placement with at least "
                                     "that many layers can start; keeping it\n", fmt(first.cuts).c_str(),
                             (long long) split_rules::kMinStageLayers);
            } else {
                std::fprintf(stderr, "hero generate: layer split auto: K=%s would give a stage fewer than %lld layers "
                                     "(a tiny expert cache there clamps the prompt chunk of every card, #1616); chose "
                                     "K=%s instead (%.1f ms per decode window, not %.1f)\n", fmt(first.cuts).c_str(),
                             (long long) split_rules::kMinStageLayers, fmt(best.cuts).c_str(), best.ms,
                             first.ms);
            }
        }
    }

    auto split_diagnosis = [&](const std::vector<int64_t>& at) {
        const int64_t c = 512;
        for (int i = 0; i < ns; ++i) {
            const int dev = devices[(size_t) i];
            const int64_t lb = i == 0 ? 0 : at[(size_t) i - 1];
            const int64_t le = i + 1 < ns ? at[(size_t) i] : layers;
            const uint64_t cn = chunk_bytes(lb, c);
            const int64_t room_mib = (int64_t) (stage_left(i, lb, le) >> 20);
            std::fprintf(stderr, "hero generate:   CUDA%d: a 512-token prompt needs %lld MiB of its own buffers "
                                 "(+512 MiB headroom); %lld MiB is left for them after its session and cache\n",
                         dev, (long long) (cn >> 20), (long long) room_mib);
        }
        std::fprintf(stderr, "hero generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                             "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
    };
    if (best.cuts.empty()) {

        std::fprintf(stderr, "hero generate: layer split auto: no placement can start the prompt path on the "
                             "figures here; choosing by decode speed alone\n");
        gate_on = false;
        search();
        if (!best.cuts.empty()) split_diagnosis(best.cuts);
    }
    if (best.cuts.empty()) {
        std::fprintf(stderr, "hero generate: --layer-split auto: no valid split for %d GPUs (this model has %lld layers)\n",
                     ns, (long long) layers);
        return {};
    }

    std::string ks;
    for (const int64_t k : best.cuts) ks += (ks.empty() ? "" : ",") + std::to_string(k);
    std::fprintf(stderr, "hero generate: layer split auto: K=%s - predicted %.1f ms per decode window; the caches "
                         "hold %lld of %zu profiled pairs (~%.1f%% of the routed mass), best of %lld placements\n",
                 ks.c_str(), best.ms, (long long) best.held, profile.size(), 100.0 * best.mass, (long long) tried);

    {
        const double lo = *std::min_element(layer_ms.begin(), layer_ms.end());
        const double hi = *std::max_element(layer_ms.begin(), layer_ms.end());
        const double llo = *std::min_element(link_scale.begin(), link_scale.end());
        const double lhi = *std::max_element(link_scale.begin(), link_scale.end());
        const bool mixed = hi > lo * 1.10 || lhi > llo * 1.10;
        const double near_pct = std::getenv("HERO_SPLIT_NEAR_TIE_PCT") ? std::atof(std::getenv("HERO_SPLIT_NEAR_TIE_PCT")) : 4.0;
        if (mixed && near_pct > 0 && ns <= 3 && best.ms > 0 && !priced.empty()) {
            const std::vector<int64_t>* alt = nullptr;
            double alt_ms = 1e30;
            for (const auto& pc : priced) {
                if (pc.first > best.ms * (1.0 + near_pct / 100.0) || pc.first >= alt_ms) continue;
                int64_t dist = 0;
                for (size_t i = 0; i < pc.second.size() && i < best.cuts.size(); ++i)
                    dist = std::max<int64_t>(dist, std::llabs(pc.second[i] - best.cuts[i]));
                if (dist < 3) continue;
                if (gate_on && !can_start(predict(pc.second).parts)) continue;
                alt = &pc.second;
                alt_ms = pc.first;
            }
            if (alt != nullptr) {
                std::string as;
                for (const int64_t k : *alt) as += (as.empty() ? "" : ",") + std::to_string(k);
                std::fprintf(stderr, "hero generate: layer split auto: NEAR TIE - K=%s is predicted %.1f ms per decode "
                                     "window, within %.1f%% of K=%s (%.1f ms); the cards differ, so the prediction may not "
                                     "rank them (it prices decode, not the prompt). To try the other: --layer-split %s\n",
                             as.c_str(), alt_ms, 100.0 * (alt_ms / best.ms - 1.0), ks.c_str(), best.ms, as.c_str());
            }
        }
    }
    return best.cuts;
}

}
