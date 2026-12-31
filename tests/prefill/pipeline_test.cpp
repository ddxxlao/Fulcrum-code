#include "hero/prefill/prefill.hpp"

#include <cstdio>
#include <cstdlib>

using hero::prefill::Prefill;

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "prefill_pipeline_test: %s\n", message);
        std::exit(1);
    }
}

int main() {
    Prefill::set_pipe(1024);
    Prefill a, b;
    a.set_pipe_request(0);
    check(a.pipe_setting() == 0 && b.pipe_setting() == 1024, "disable only the current request");
    b.set_pipe_request(512);
    a.set_pipe_request(-1);
    check(a.pipe_setting() == 1024 && b.pipe_setting() == 512, "restore the configured setting");
    check(a.plan_chunk(4096) == 0, "one stage needs no pipeline plan");
    check(Prefill::pipeline_chunk(4096, 1024, 1, 512) == 1024, "single stage");
    check(Prefill::pipeline_chunk(0, 1024, 2, 512) == 1024, "empty prompt");
    check(Prefill::pipeline_chunk(8192, 4096, 2, 512) == 2048, "balance two stages");
    check(Prefill::pipe_key(0) != Prefill::pipe_key(1), "disabled and auto differ");
    check(Prefill::pipe_key(512.1) == Prefill::pipe_key(512.4), "equivalent rounded costs");
}
