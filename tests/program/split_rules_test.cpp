#include <cstdio>
#include <cstdlib>
#include <vector>

#include "hero/program/layer_placement.hpp"

using namespace hero::program::split_rules;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void check_placement() {
    using namespace hero::program::placement;
    const auto room = [](int, int64_t, int64_t) { return int64_t(4) << 30; };
    const auto slot = [](int64_t) { return int64_t(1024); };
    const auto chunk = [](int64_t, int64_t n) { return uint64_t(n) << 10; };
    const PromptBudget budget{1024, 85, true, 8192};
    std::vector<std::pair<int32_t, int32_t>> profile;
    for (int layer = 0; layer < 24; ++layer) profile.emplace_back(layer, 0);
    for (int n : {2, 3, 4}) {
        std::vector<int> devices;
        std::vector<int64_t> expected;
        for (int i = 0; i < n; ++i) {
            devices.push_back(i);
            if (i) expected.push_back(i * 24 / n);
        }
        const std::vector<double> speed(n, 1.0);
        const auto cuts = choose_cuts(24, devices, speed, speed, profile, budget, room, slot, chunk);
        CHECK(cuts == expected);
        CHECK(choose_cuts(n, devices, speed, speed, profile, budget, room, slot, chunk).empty());
    }
    const std::vector<double> weights(24, 1.0);
    const auto price = [&](int cut) {
        return estimate({cut}, 24, {1, 1}, {1, 1}, profile, weights, 24, 190, room, slot);
    };
    const auto a = price(6);
    const auto b = price(18);
    CHECK(a.parts[0].cnt == 6 && a.parts[1].cnt == 18 && a.parts[0].used == 6 * 1024);
    CHECK(b.parts[0].cnt == 18 && b.parts[1].cnt == 6 && b.parts[0].used == 18 * 1024);
    CHECK(a.mass == 1.0 && a.held == 24 && a.ms == 24);
    std::vector<PartStat> parts{{0, 12, 0, 0, int64_t(1536) << 20}, {12, 24, 0, 0, int64_t(1536) << 20}};
    CHECK(can_start_prompt(parts, {0, 1}, budget, chunk));
    --parts.back().cap;
    CHECK(!can_start_prompt(parts, {0, 1}, budget, chunk));
}

int main() {
    check_placement();

    CHECK(smallest_stage({2, 3, 20}, 48) == 1);
    CHECK(has_tiny_stage({2, 3, 20}, 48));

    CHECK(smallest_stage({4, 8, 24}, 48) == 4);
    CHECK(!has_tiny_stage({4, 8, 24}, 48));

    CHECK(!has_tiny_stage({12, 24, 36}, 48));
    CHECK(!has_tiny_stage({24}, 48));
    CHECK(has_tiny_stage({47}, 48));
    CHECK(has_tiny_stage({2}, 48));
    CHECK(!has_tiny_stage({3}, 48));
    CHECK(smallest_stage({}, 48) == 48);

    CHECK(restriction_possible(48, 4));
    CHECK(restriction_possible(12, 4));
    CHECK(!restriction_possible(11, 4));
    CHECK(!restriction_possible(48, 1));

    {
        const int64_t L = 48, E = 512, blob = 2 << 20, MiB = 1 << 20;
        const std::vector<int64_t> room{29000 * MiB, 26200 * MiB};
        std::vector<int64_t> need(L + 1, 0);
        for (int64_t l = 0; l < L; ++l) need[(size_t) l + 1] = need[(size_t) l] + E * blob;
        auto session = [&](int64_t lb, int64_t le) { return (le - lb) * 40 * MiB; };
        std::vector<Placement> c;
        for (int64_t k = 2; k < L; ++k) {
            Placement p;
            p.cuts = {k};
            p.min_spare = min_spare(p.cuts, L, room, need, session);

            double missing = 0;
            for (int i = 0; i < 2; ++i) {
                const int64_t lb = i == 0 ? 0 : k, le = i == 0 ? k : L;
                const int64_t fit = (room[(size_t) i] - session(lb, le)) / blob;
                const int64_t want = (le - lb) * E;
                if (fit < want) missing += (double) (want - (fit > 0 ? fit : 0));
            }
            p.ms = 48 * 0.5 + 190.0 * missing / (double) (L * E);
            c.push_back(p);
        }
        const size_t plain = fastest(c), head = pick_with_headroom(c, 0.002);

        CHECK(c[plain].ms == c[head].ms);
        CHECK(c[plain].cuts[0] < c[head].cuts[0]);
        CHECK(c[plain].min_spare < 1024 * MiB);
        CHECK(c[head].min_spare > 1536 * MiB);

        for (const Placement& p : c)
            if (p.ms == c[plain].ms) CHECK(p.min_spare <= c[head].min_spare);
        std::printf("split_rules_test: #1440 plain K=%lld (spare %lld MiB), headroom K=%lld (spare %lld MiB)\n",
                    (long long) c[plain].cuts[0], (long long) (c[plain].min_spare / MiB), (long long) c[head].cuts[0],
                    (long long) (c[head].min_spare / MiB));

        std::vector<Placement> two{{{10}, 100.0, 0}, {{20}, 101.0, 5000 * MiB}};
        CHECK(pick_with_headroom(two, 0.002) == 0);
        CHECK(pick_with_headroom(two, 0.02) == 1);

        std::vector<Placement> same{{{10}, 100.0, 7}, {{20}, 100.0, 7}};
        CHECK(pick_with_headroom(same, 0.0) == 0);
        CHECK(pick_with_headroom({}, 0.1) == 0);
    }

    {

        const std::vector<double> x1 = link_miss_scale({24.0, 1.6});
        CHECK(x1[0] == 1.0 && x1[1] > 14.9 && x1[1] < 15.1);

        const std::vector<double> eq = link_miss_scale({12.0, 12.0});
        CHECK(eq[0] == 1.0 && eq[1] == 1.0);

        const std::vector<double> mod = link_miss_scale({11.4, 5.9});
        CHECK(mod[0] == 1.0 && mod[1] == 1.0);

        const std::vector<double> big = link_miss_scale({26.0, 6.0, 0.2, -1.0});
        CHECK(big[0] == 1.0 && big[1] > 4.3 && big[1] < 4.4 && big[2] == 64.0 && big[3] == 1.0);
        CHECK(link_miss_scale({-1.0, -1.0})[1] == 1.0);
    }

    {
        const int64_t MiB = 1 << 20, L = 48;
        const std::vector<int64_t> room{14500 * MiB, 5632 * MiB};
        const std::vector<int64_t> f = share_floors(room, L);
        CHECK(f.size() == 2 && f[0] == 34 && f[1] == 13);
        CHECK(floors_exceed_minimum(f));

        CHECK(below_floors({45}, L, f));
        CHECK(below_floors({47}, L, f));
        CHECK(!below_floors({35}, L, f));
        CHECK(!below_floors({34}, L, f));
        CHECK(below_floors({36}, L, f));
        CHECK(below_floors({33}, L, f));

        const std::vector<int64_t> r = share_floors({room[1], room[0]}, L);
        CHECK(r[0] == 13 && r[1] == 34);
        CHECK(below_floors({3}, L, r));
        CHECK(!below_floors({13}, L, r));
        CHECK(!below_floors({14}, L, r));

        auto pick = [&](const std::vector<int64_t>& fl) {
            int64_t best_k = -1;
            double best = 1e30;
            for (int64_t k = 2; k < L; ++k) {
                if (!fl.empty() && below_floors({k}, L, fl)) continue;
                if (smallest_stage({k}, L) < (fl.empty() ? kMinStageLayers : 0)) continue;
                const double ms = (double) k * 1.45 + (double) (L - k) * 0.82;
                if (ms < best) { best = ms; best_k = k; }
            }
            return best_k;
        };
        CHECK(pick({}) == 3);
        CHECK(pick(r) == 13);
        std::printf("split_rules_test: #2644 floors %lld,%lld; 3060 first: old retry K=%lld, share retry K=%lld\n",
                    (long long) f[0], (long long) f[1], (long long) pick({}), (long long) pick(r));

        const std::vector<int64_t> eq = share_floors({10000 * MiB, 10000 * MiB}, L);
        CHECK(eq[0] == 24 && eq[1] == 24);
        const std::vector<int64_t> three = share_floors({1 * MiB, 1 * MiB, 30000 * MiB}, 12);
        CHECK(three[0] == 3 && three[1] == 3 && three[2] == 6);
        CHECK(share_floors({0, 0}, L)[0] == kMinStageLayers && share_floors({-5, 0}, L)[1] == kMinStageLayers);
        CHECK(!floors_exceed_minimum(share_floors({0, 0}, L)));
        CHECK(!below_floors({}, 48, {}));
    }
    if (failed == 0) std::printf("split_rules_test: ok\n");
    return failed ? 1 : 0;
}
