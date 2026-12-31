#include "fulcrum/generation.hpp"
#include "hero/program/pipeline_window.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

using hero::program::PipelineWindow;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "pipeline_window_test: %s\n", message);
        std::exit(1);
    }
}

static void check_transition_order() {
    PipelineWindow w;
    check(!w.prepare() && !w.start_front() && !w.start_tail(), "empty window");
    w.T = 2;
    check(w.prepare() && !w.prepare() && w.diagnostic_bits() == 1, "prepare once");
    PipelineWindow gated = w;
    check(gated.gate() && gated.proposed() && !gated.ready() && !gated.start_front(), "gated proposal");
    check(!w.record_commit(0) && w.start_front() && !w.gate(), "running stage cannot commit");
    check(!w.finish_tail() && !w.start_front() && !w.start_tail(), "no overlapping stage owners");
    check(w.finish_front(2) && !w.finish_front(2) && w.stage() == 1, "advance exactly once");
    check(w.record_commit(0) && !w.record_commit(0) && !w.record_commit(1), "commit only completed stages");
    check(!w.start_tail() && w.start_front() && w.finish_front(2), "second front stage");
    check(!w.start_front() && w.start_tail() && !w.start_tail(), "tail runs exactly once");
    check(!w.verified() && w.finish_tail() && !w.finish_tail(), "publish only verified results");
    check(w.diagnostic_bits() == 63 && w.committed(0) && !w.committed(1), "rollback mask");
}

static void check_handoff(int length, int mismatch) {
    PipelineWindow active, next;
    active.T = length;
    active.p = 12;
    next.T = 1;
    next.p = active.p + length;
    std::array<int32_t, hero::kernels::kVerifyMaxT> predictions{};
    for (int i = 0; i < length; ++i) {
        active.tok[i] = i + 1;
        predictions[i] = i + 2;
    }
    next.tok[0] = length + 1;
    if (mismatch < length) predictions[mismatch] = -1;
    check(active.prepare() && active.start_front() && active.finish_front(1), "front complete");
    check(next.prepare() && next.start_front(), "overlap next proposal");
    const int accepted = fulcrum::accepted_drafts({active.tok, size_t(length)}, predictions);
    const int32_t output = predictions[length - 1];
    check(!active.matches(next, accepted, output), "no handoff before tail");
    check(active.start_tail() && active.finish_tail(), "tail complete");
    check(active.matches(next, accepted, output) == (mismatch == length), "reject any incorrect input");
    ++next.p;
    check(!active.matches(next, accepted, output), "reject stale position even if tokens match");
}

int main() {
    check_transition_order();
    for (int n = 1; n <= hero::kernels::kVerifyMaxT; ++n)
        for (int miss = 0; miss <= n; ++miss) check_handoff(n, miss);
}
