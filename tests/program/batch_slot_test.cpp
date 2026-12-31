#include "hero/program/batch_slot.hpp"

#include <cstdio>
#include <cstdlib>
#include <string_view>

using hero::program::BatchSlot;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "batch_slot_test: %s\n", what);
        std::exit(1);
    }
}

static void check_serial_equivalence() {
    constexpr int width = hero::kernels::kVerifyMaxT;
    constexpr int limit = 23;
    const auto next = [](int32_t x, int64_t pos) { return int32_t((x * 31 + pos * 13 + 1) % 997); };
    std::vector<int32_t> serial{1, 2};
    while (serial.size() <= limit) serial.push_back(next(serial.back(), serial.size() - 1));
    for (int rows = 1; rows <= width; ++rows) {
        for (int mask = 0; mask < (1 << (rows - 1)); ++mask) {
            BatchSlot slot;
            slot.admit(2, 1, limit, {1}, true, false);
            while (slot.active()) {
                int32_t input[width]{slot.x}, output[width]{};
                for (int t = 0; t < rows; ++t) {
                    output[t] = next(input[t], slot.p + t);
                    if (t + 1 < rows) input[t + 1] = output[t] + ((mask >> t) & 1);
                }
                const int keep = slot.verified_prefix(input, output, rows, {}, 64);
                check(keep > 0 && keep <= rows, "bounded progress");
                for (int t = 0; t < keep; ++t) {
                    const size_t pos = slot.ids.size();
                    check(slot.active() && pos < limit, "no commit after completion");
                    check(input[t] == serial[pos] && output[t] == serial[pos + 1], "serial token equality");
                    slot.commit(input[t], output[t], {}, 64, true);
                }
            }
            check(slot.cached() && slot.ids.size() == limit &&
                  std::equal(slot.ids.begin(), slot.ids.end(), serial.begin()), "exact committed prefix");
        }
    }
}

int main() {
    check_serial_equivalence();
    hero::program::BatchGroup group;
    check(!group.inflight(), "idle pipeline");
    group.begin();
    check(group.inflight() && group.at_stage(0), "launch first stage");
    group.advance(3);
    check(group.at_stage(1) && group.since == 3, "handoff after completion");
    group.finish();
    check(!group.inflight() && !group.at_stage(1), "release final stage");
    group.begin();
    check(group.at_stage(0), "reuse completed group");

    BatchSlot slot;
    const std::vector<int64_t> eos{9};
    const int32_t input[]{2, 3, 4, 5};
    const int32_t output[]{3, 4, 6, 7};
    slot.cancel();
    check(!slot.active() && !slot.cached() && !slot.cancelling(), "cancel on empty");
    slot.park_prompt({1}, true, nullptr, false);
    check(slot.partial() && slot.cached() && !slot.active(), "park partial prompt");
    slot.consume_plan();
    check(!slot.partial() && slot.cached(), "resume once");
    slot.discard_cache();
    check(!slot.cached(), "slot reused by another batch");
    slot.admit(2, 1, 10, {1}, true, false);
    check(slot.active() && !slot.cached() && !slot.cancelling(), "admit");
    check(slot.verified_prefix(input, output, 4, eos, 12) == 3, "stop after first incorrect proposal");
    check(slot.verified_prefix(input, output, 4, {3}, 12) == 1, "stop at EOS");
    check(slot.verified_prefix(input, output, 4, eos, 4) == 2, "bound by context");
    check(slot.verified_prefix(input, output, 0, eos, 12) == 0, "empty window");
    check(!slot.commit(2, 3, eos, 12, true) && slot.x == 3 && slot.p == 2, "advance");
    slot.cancel();
    check(slot.cancelling() && slot.verified_prefix(input + 1, output + 1, 3, eos, 12) == 1, "cancel stops speculation");
    check(std::string_view(slot.commit(3, 4, eos, 12, true)) == "cancel", "cancel finishes pending row");
    check(slot.cached() && !slot.active() && slot.ids == std::vector<int32_t>({1, 2, 3}), "only verified inputs cached");
    slot.admit(2, 1, 2, {1}, true, false);
    check(slot.verified_prefix(input, output, 4, eos, 12) == 1, "bound by remaining tokens");
    slot.tainted = true;
    check(std::string_view(slot.commit(2, 3, eos, 12, true)) == "length" && !slot.cached(), "tainted cache");
    slot.admit(2, 1, 5, {1}, false, true);
    slot.cancel();
    check(std::string_view(slot.commit(2, 9, eos, 12, true)) == "stop" && !slot.cached(), "EOS priority and image cache");
    slot.admit(2, 1, 5, {1}, true, false);
    slot.draft_ready = true;
    slot.checks.emplace_back();
    slot.fail();
    check(!slot.active() && !slot.cached() && slot.checks.empty() && !slot.draft_ready, "nonfinite");
    slot.admit(2, 1, 5, {1}, true, false);
    check(slot.active() && !slot.tainted && !slot.cancelling(), "recover");
}
