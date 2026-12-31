#include "hero/core/batch_rows.hpp"
#include "hero/core/window_progress.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
const char* run(const int* rows, const long long* p, int S, int n_slots, int max_t, int hbase, bool handoff) {
    int64_t pos[8];
    for (int t = 0; t < S; ++t) pos[t] = p[t];
    return hero::core::batch_rows_error(rows, S, pos, n_slots, max_t, hbase, handoff, 8);
}
}

int main() {
    using hero::core::batch_rows_error;
    {
        hero::core::WindowProgress stage;
        check(!stage.complete() && !stage.finish(), "an empty stage cannot publish results");
        check(!stage.advance() && !stage.serve_all() && !stage.launch(-1), "no work before launch");
        check(stage.stage() && stage.stage() && stage.staged(), "a proposal may replace a staged window");
        check(stage.launch(4) && !stage.staged(), "launch consumes the proposal");
        check(!stage.stage() && !stage.launch(1), "an active window owns its rows");
        for (int i = 0; i < 4; ++i) {
            check(stage.needs_service() && stage.served() == i, "layer sequence");
            check(!stage.complete() && !stage.finish(), "cannot finish a partial window");
            stage.advance();
        }
        check(!stage.advance() && !stage.serve_all(), "never advance past the final layer");
        check(!stage.needs_service() && !stage.finish(), "GPU completion still pending");
        check(stage.complete() && stage.ready() && !stage.stage(), "ready results cannot be overwritten");
        check(stage.finish() && !stage.finish(), "one completion per window");
        check(stage.launch(2) && stage.served() == 0, "direct launch resets the layer cursor");
        stage.serve_all();
        check(stage.complete() && stage.finish(), "all-resident window");
        int32_t rows[6]{};
        hero::core::write_commit_rows(rows, 4, 8, 4);
        check(rows[0] == 4 && rows[1] == 3 && rows[5] == 11, "commit all four inputs");
        hero::core::write_commit_rows(rows, 4, 12, 1);
        check(rows[0] == 1 && rows[1] == 0 && rows[2] == 12 && rows[3] == -1 && rows[4] == -1 &&
              rows[5] == -1, "partial commit clears stale KV positions and selects the matching recurrent row");
    }

    {
        const int rows[] = {0, 1, 2};
        const long long pos[] = {10, 500, 3};
        check(run(rows, pos, 3, 3, 8, 0, false) == nullptr, "one row per slot");
        check(run(rows, pos, 3, 3, 8, 0, true) == nullptr, "one row per slot through the hand-off");
    }

    {
        const int rows[] = {1, 1, 0, 0};
        const long long pos[] = {40, 41, 7, 8};
        check(run(rows, pos, 4, 2, 8, 0, false) == nullptr, "two rows per slot, one stage");
        check(run(rows, pos, 4, 2, 8, 0, true) == nullptr, "two rows per slot across a layer split (S > slots)");
    }

    {
        const int rows[] = {0, 0, 1, 1, 2, 2, 3, 3};
        const long long pos[] = {1, 2, 5, 6, 9, 10, 20, 21};
        check(run(rows, pos, 8, 4, 8, 0, true) == nullptr, "eight rows fill the hand-off");
        check(run(rows, pos, 8, 4, 8, 1, true) != nullptr, "a group past the hand-off's end");
        check(run(rows, pos, 8, 4, 8, 1, false) == nullptr, "no hand-off: the base does not bound the rows");
    }

    {
        const int rows[] = {0, 1, 0};
        const long long pos[] = {5, 9, 6};
        check(run(rows, pos, 3, 2, 8, 0, false) != nullptr, "a slot's rows must be contiguous");
    }
    {
        const int rows[] = {0, 0};
        const long long pos[] = {5, 7};
        check(run(rows, pos, 2, 1, 8, 0, false) != nullptr, "a slot's rows need consecutive positions");
    }
    {
        const int rows[] = {0, 2};
        const long long pos[] = {5, 7};
        check(run(rows, pos, 2, 2, 8, 0, false) != nullptr, "a slot past the slots held");
        const int neg[] = {-1};
        const long long p1[] = {1};
        check(run(neg, p1, 1, 2, 8, 0, false) != nullptr, "a negative slot");
    }
    {
        const int rows[] = {0, 0, 0};
        const long long pos[] = {1, 2, 3};
        check(run(rows, pos, 3, 1, 2, 0, false) != nullptr, "more rows than the window holds");
        check(run(rows, pos, 0, 1, 8, 0, false) != nullptr, "an empty window");
        check(run(rows, pos, 3, 1, 8, -1, false) != nullptr, "a negative hand-off base");
        check(run(rows, pos, 3, 1, 8, 0, false) == nullptr, "three rows of one slot are a group");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("batch_rows_test: ok\n");
    return EXIT_SUCCESS;
}
