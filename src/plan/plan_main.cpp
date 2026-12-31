#include "hero/plan/plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
    uint64_t ctx = 20480;
    uint64_t free_vram = 12ull * 1000 * 1000 * 1000;
    hero::plan::Costs costs;
    bool state_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](uint64_t& out) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            out = std::strtoull(argv[++i], nullptr, 10);
        };
        if (a == "--max-context")
            next(ctx);
        else if (a == "--vram")
            next(free_vram);
        else if (a == "--dense")
            next(costs.dense_bytes);
        else if (a == "--embd")
            next(costs.embd_bytes);
        else if (a == "--workspace")
            next(costs.workspace_bytes);
        else if (a == "--state") {
            next(costs.state_bytes);
            state_given = true;
        } else if (a == "--pool") {
            uint64_t v = 0;
            next(v);
            free_vram = v;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: hero-plan [--max-context N] [--vram BYTES] [--dense B] [--embd B]\n"
                        "                   [--workspace B] [--state B] [--pool B]\n"
                        "  --state defaults to the geometry's own GDN recurrence + conv history, NOT to 0:\n"
                        "  the flag used to default to zero and nothing passed it, so the planner silently\n"
                        "  planned without 117.7 MB (85 expert slots) of non-evictable state.\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    if (!state_given) costs.state_bytes = hero::plan::state_bytes(hero::plan::Geometry{});

    const uint64_t pool = free_vram > costs.dense_bytes + costs.embd_bytes
                              ? free_vram - costs.dense_bytes - costs.embd_bytes
                              : 0;
    try {
        const hero::plan::Plan p = hero::plan::make_plan(ctx, hero::plan::Geometry{}, costs,
                                                             pool ? pool : hero::plan::vram_pool_bytes());
        std::printf("%s", hero::plan::to_string(p).c_str());
        return 0;
    } catch (const hero::plan::DoesNotClose& e) {
        std::fprintf(stderr, "hero-plan: %s\n", e.what());
        return 1;
    }
}
