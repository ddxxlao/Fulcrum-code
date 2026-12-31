#include "fulcrum/routing.hpp"

#include <cstdio>
#include <random>
#include <vector>

using namespace fulcrum;

int main() {
    RoutingPlan plan;
    const auto lookup = [](int32_t e) {
        if (e < 0 || e >= 512) return Residency::Invalid;
        if (e % 7 == 0) return Residency::Peer;
        if (e % 11 == 0) return Residency::Remote;
        return e % 3 == 0 ? Residency::Device : Residency::Host;
    };
    std::mt19937 rng(42);
    for (int run = 0; run < 2048; ++run) {
        const int width = 1 + rng() % 16;
        const int count = (1 + rng() % (RoutingPlan::capacity / width)) * width;
        const int threshold = rng() % width;
        std::vector<int32_t> ids(count);
        for (auto& id : ids) id = int(rng() % (run % 2 ? 17 : 540)) - 2;
        int calls = 0;
        if (!plan.build(ids, width, threshold, [&](int32_t id) { ++calls; return lookup(id); })) return 1;
        int hits = 0, misses = 0, skipped = 0, groups = 0;
        for (int i = 0; i < count; ++i) {
            if (std::find(ids.begin(), ids.begin() + i, ids[i]) != ids.begin() + i) continue;
            if (groups >= int(plan.groups().size())) return 1;
            const auto& group = plan.groups()[groups++];
            if (group.first != i || group.expert != ids[i]) return 1;
            std::vector<int> expected, actual;
            int rank = width;
            for (int j = i; j < count; ++j) if (ids[j] == ids[i]) {
                expected.push_back(j);
                rank = std::min(rank, j % width);
            }
            plan.for_each_entry(i, [&](int j) { actual.push_back(j); });
            if (expected != actual || group.rank != rank) return 1;
            auto residency = lookup(ids[i]);
            if (residency == Residency::Host && threshold > 0 && rank >= threshold)
                residency = Residency::Skipped;
            if (residency != group.residency) return 1;
            hits += residency == Residency::Device;
            misses += residency == Residency::Host;
            skipped += residency == Residency::Skipped;
        }
        if (hits != plan.hits() || misses != plan.misses() || skipped != plan.skipped() ||
            groups != calls || groups != int(plan.groups().size())) return 1;
    }
    std::vector<int32_t> full(RoutingPlan::capacity);
    for (int i = 0; i < int(full.size()); ++i) full[i] = i;
    if (!plan.build(full, 16, 0, lookup) || plan.groups().size() != full.size()) return 1;
    if (plan.build(full, 3, 0, lookup) || plan.build(full, 0, 0, lookup)) return 1;
    full.push_back(10);
    if (plan.build(full, 1, 0, lookup) || !plan.groups().empty()) return 1;
    std::puts("Routing matches the reference for 2048 windows");
}
