#include "hero/kernels/window_start.hpp"
#include "hero/prefill/kva.hpp"
#include "hero/prefill/kva_floor.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace hero::prefill;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void clear_all() {
    for (const char* k : {"HERO_KVA", "HERO_KVA_SPLIT", "HERO_KVA_SUFFIX", "HERO_KVA_MIN_PROMPT", "HERO_KVA_PARITY",
                          "HERO_KVA_CAPTURE", "HERO_KVA_CAPTURE_FP32", "HERO_KVA_ORACLE", "HERO_KVA_ORACLE_FP32",
                          "HERO_KVA_PROJECTOR", "HERO_KVA_MODE", "HERO_KVA_ONLY", "HERO_KVA_DRAFT_FLOOR", "HERO_KVA_SKIP", "HERO_KVA_ANY_MODEL"})
        unset(k);
}
static bool is(const char* got, const char* want) { return got != nullptr && std::strcmp(got, want) == 0; }

int main() {

    clear_all();
    {
        const KvaConfig c = kva_config_from_env();
        CHECK(!c.on && !c.explicit_on);
        CHECK(c.split == 36 && c.min_prompt == 4096 && c.suffix_env == 0 && kKvaSplitDefault == 36);
        CHECK(c.mode == KvaConfig::Mode::Identity && c.only == KvaConfig::Only::All && !c.capture);
        KvaEngine eng;
        CHECK(!c.wants_cell_floor(eng, true));
        CHECK(is(c.decline(eng, 0, 30000, 0, -1, 48), "off (HERO_KVA is not 1)"));
    }
    put("HERO_KVA", "0");
    { const KvaConfig c = kva_config_from_env(); CHECK(!c.on && !c.explicit_on); }
    put("HERO_KVA", "1");
    { const KvaConfig c = kva_config_from_env(); CHECK(c.on && c.explicit_on); }
    put("HERO_KVA", "");
    { const KvaConfig c = kva_config_from_env(); CHECK(!c.on && !c.explicit_on); }
    clear_all();
    put("HERO_KVA", "1");

    {
        const KvaConfig c = kva_config_from_env();
        CHECK(c.on && c.split == 36 && c.effective_suffix() == kKvaSuffixDefault && kKvaSuffixDefault == 2048);
        put("HERO_KVA_SPLIT", "30");
        CHECK(kva_config_from_env().split == 30);
        unset("HERO_KVA_SPLIT");
        put("HERO_KVA_SUFFIX", "3000");
        const KvaConfig e = kva_config_from_env();
        CHECK(e.effective_suffix() == 3000);
        unset("HERO_KVA_SUFFIX");
    }

    {
        const KvaConfig c = kva_config_from_env();
        KvaEngine eng;
        bool routine = false;

        CHECK(c.decline(eng, 0, 14600, 0, -1, 48) == nullptr);
        CHECK(c.decline(eng, 0, 14600, 0, 48, 48) == nullptr);

        CHECK(is(c.decline(eng, 9000, 14600, 0, -1, 48, false, false, &routine), "a continuation read (pos0 != 0)") && routine);

        CHECK(is(c.decline(eng, 0, 3000, 0, -1, 48, false, false, &routine), "the prompt is shorter than HERO_KVA_MIN_PROMPT") && routine);
        CHECK(c.decline(eng, 0, 4096, 0, -1, 48) == nullptr);
        put("HERO_KVA_SUFFIX", "5000");
        { const KvaConfig s = kva_config_from_env();
          CHECK(is(s.decline(eng, 0, 5000, 0, -1, 48, false, false, &routine), "the suffix leaves too few positions to approximate") && routine);
          CHECK(s.decline(eng, 0, 5065, 0, -1, 48) == nullptr); }
        unset("HERO_KVA_SUFFIX");

        CHECK(is(c.decline(eng, 0, 14600, 24, -1, 48, false, false, &routine), "a layer split (not the whole trunk)") && !routine);
        CHECK(is(c.decline(eng, 0, 14600, 0, 24, 48), "a layer split (not the whole trunk)"));
        CHECK(is(c.decline(eng, 0, 14600, 0, -1, 48, true), "a prompt with pictures"));
        CHECK(is(c.decline(eng, 0, 14600, 0, -1, 48, false, true), "the DFlash2 drafter reads the late layers' hidden states"));

        KvaEngine blocked = eng;
        blocked.blocked = "batch slots (--batch)";
        CHECK(is(c.decline(blocked, 0, 14600, 0, -1, 48, false, false, &routine), "batch slots (--batch)") && !routine);

        CHECK(is(c.decline(eng, 0, 14600, 0, -1, 40, false, false, &routine, true), kKvaShapeReason) && !routine);
        CHECK(is(c.decline(eng, 0, 3000, 0, -1, 40, false, false, &routine, true), "the prompt is shorter than HERO_KVA_MIN_PROMPT") && routine);
        CHECK(c.decline(eng, 0, 14600, 0, -1, 48, false, false, &routine, false) == nullptr);
        put("HERO_KVA_ANY_MODEL", "1");
        { const KvaConfig a = kva_config_from_env(); CHECK(a.any_model && a.decline(eng, 0, 14600, 0, -1, 40, false, false, nullptr, true) == nullptr); }
        unset("HERO_KVA_ANY_MODEL");
        CHECK(!kva_config_from_env().any_model);

        put("HERO_KVA_CAPTURE", "/tmp/kva-cap");
        { const KvaConfig o = kva_config_from_env(); CHECK(o.capture && is(o.decline(eng, 0, 14600, 0, -1, 48), "capture mode")); }
        unset("HERO_KVA_CAPTURE");
    }
    clear_all();

    put("HERO_KVA_ORACLE", "/tmp/o");
    put("HERO_KVA_ORACLE_FP32", "1");
    put("HERO_KVA_ONLY", "qsa");
    put("HERO_KVA_SPLIT", "30");
    put("HERO_KVA_MIN_PROMPT", "1024");
    {
        const KvaConfig c = kva_config_from_env();
        CHECK(c.mode == KvaConfig::Mode::Oracle && c.oracle_fp32 && c.oracle_dir == "/tmp/o");
        CHECK(c.only == KvaConfig::Only::Qsa && c.split == 30 && c.min_prompt == 1024);
    }
    clear_all();

    {
        CHECK(kva_config_from_env().skip == KvaConfig::Skip::StateOnly);
        put("HERO_KVA_SKIP", "moe");
        CHECK(kva_config_from_env().skip == KvaConfig::Skip::Moe);
        put("HERO_KVA_SKIP", "state");
        CHECK(kva_config_from_env().skip == KvaConfig::Skip::StateOnly);
        put("HERO_KVA_SKIP", "bogus");
        CHECK(kva_config_from_env().skip == KvaConfig::Skip::StateOnly);
        unset("HERO_KVA_SKIP");
    }

    {
        KvaEngine eng;
        put("HERO_KVA", "1");
        const KvaConfig on = kva_config_from_env();
        CHECK(on.on && !on.draft_floor && !on.wants_cell_floor(eng, true));
        put("HERO_KVA_DRAFT_FLOOR", "1");
        const KvaConfig fl = kva_config_from_env();
        CHECK(fl.draft_floor && fl.wants_cell_floor(eng, true));
        CHECK(!fl.wants_cell_floor(eng, false));
        KvaEngine blocked;
        blocked.blocked = "batch slots (--batch)";
        CHECK(!fl.wants_cell_floor(blocked, true));
        put("HERO_KVA", "0");
        const KvaConfig off = kva_config_from_env();
        CHECK(!off.wants_cell_floor(eng, true));
        clear_all();
    }

    {
        using hero::kernels::window_start;
        bool same = true;
        for (int window : {1, 2, 64, 2048, 32768, 0x7fffffff})
            for (int n_kv : {0, 1, 2, 63, 64, 65, 2047, 2048, 2049, 4096, 14000, 32768, 32769, 100000}) {
                const int plain = n_kv > window ? n_kv - window : 0;
                if (window_start(n_kv, window, 0) != plain) same = false;
            }
        CHECK(same);
        CHECK(window_start(14000, 32768, 11264) == 11264);
        CHECK(window_start(14000, 2048, 11264) == 11952);
        CHECK(window_start(14000, 32768, 20000) == 13999);
        CHECK(window_start(14000, 32768, 14000) == 13999);
        CHECK(window_start(1, 32768, 5) == 0);
        CHECK(window_start(0, 32768, 5) == 0);
    }

    {
        KvaFloorRegistry reg;
        std::vector<int64_t> doc;
        for (int i = 0; i < 20000; ++i) doc.push_back(1000 + (i * 7919) % 5000);
        CHECK(reg.floor_for(doc.data(), (int64_t) doc.size()) == 0);
        reg.note(doc.data(), 11264);
        CHECK(reg.floor_for(doc.data(), 20000) == 11264);
        CHECK(reg.floor_for(doc.data(), 5000) == 5000);
        std::vector<int64_t> other(doc);
        for (int i = 0; i < 20000; ++i) other[(size_t) i] += 1;
        CHECK(reg.floor_for(other.data(), 20000) == 0);
        std::vector<int64_t> shared(doc.begin(), doc.begin() + 3000);
        for (int i = 3000; i < 9000; ++i) shared.push_back(900000 + i);
        CHECK(reg.floor_for(shared.data(), 9000) == 3000);
        reg.note(doc.data(), 11264);
        CHECK(reg.size() == 1);
        KvaFloorRegistry small(2);
        for (int k = 0; k < 5; ++k) { std::vector<int64_t> d(100, k); small.note(d.data(), 100); }
        CHECK(small.size() == 2);
        reg.clear();
        CHECK(reg.floor_for(doc.data(), 20000) == 0);
    }

    if (fails == 0) std::printf("kva_test: ok\n");
    return fails == 0 ? 0 : 1;
}
