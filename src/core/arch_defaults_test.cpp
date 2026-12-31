#include "hero/core/arch_defaults.hpp"
#include "hero/core/gfx12_platform_defaults.hpp"
#include "hero/core/sm120_series.hpp"
#include "hero/core/defaults_026.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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

int main() {
    using namespace hero::core;
    unset("HERO_GFX1151_DEFAULTS");

    CHECK(arch_default_env("gfx1100").empty());
    CHECK(arch_default_env("gfx1150").empty());
    CHECK(arch_default_env("gfx1152").empty());
    CHECK(arch_default_env("gfx11510").empty());
    CHECK(arch_default_env("").empty());
    CHECK(arch_default_env(nullptr).empty());

    for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() >= 10);
        for (const auto& kv : t) {
            CHECK(kv.first.rfind("HERO_", 0) == 0);
            for (const char* bits : {"HERO_PF_GEMM", "HERO_PF_FUSED", "HERO_HC_UPMIX", "HERO_PA_FAST", "HERO_HIP_WMMA",
                                     "HERO_SELECT_WMMA", "HERO_HC_Q8", "HERO_PF_HCDOWN", "HERO_WMMA_GEMM"})
                CHECK(kv.first != bits);
        }
    }

    {
        auto find = [](const std::vector<std::pair<std::string, std::string>>& t, const char* k) -> const std::string* {
            for (const auto& kv : t) if (kv.first == k) return &kv.second;
            return static_cast<const std::string*>(nullptr);
        };
        for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
            const auto lin = arch_default_env(a, false, false);
            const auto win = arch_default_env(a, false, true);
            const auto lin26 = arch_default_env(a, true, false);
            const auto win26 = arch_default_env(a, true, true);
            const std::string* l = find(lin, "HERO_SH_STREAM");
            CHECK(l != nullptr && *l == "1");
            CHECK(find(win, "HERO_SH_STREAM") == nullptr);
            CHECK(find(win26, "HERO_SH_STREAM") != nullptr);
            CHECK(find(lin26, "HERO_SH_STREAM") != nullptr);
            CHECK(win26 == lin26 && win26 == lin);
            CHECK(win.size() + 1 == lin.size());
            for (const auto& kv : win) CHECK(find(lin, kv.first.c_str()) != nullptr && *find(lin, kv.first.c_str()) == kv.second);
        }

        for (const char* a : {"gfx1100", "gfx1030", "gfx1103", "gfx1150", "gfx1152", "gfx1201", "gfx1200", ""}) {
            CHECK(arch_default_env(a, false, true) == arch_default_env(a, false, false));
            CHECK(arch_default_env(a, true, true) == arch_default_env(a, true, false));
        }
        CHECK(arch_default_env(nullptr, false, true).empty());

        unset("HERO_DEFAULTS");
#if defined(_WIN32)
        CHECK(arch_default_env("gfx1151") == arch_default_env("gfx1151", false, true));
        CHECK(find(arch_default_env("gfx1151"), "HERO_SH_STREAM") == nullptr);
#else
        CHECK(arch_default_env("gfx1151") == arch_default_env("gfx1151", false, false));
        CHECK(find(arch_default_env("gfx1151"), "HERO_SH_STREAM") != nullptr);
#endif

        unset("HERO_QFUSE");
        put("HERO_SH_STREAM", "1");
        apply_arch_defaults("gfx1151");
        CHECK(std::getenv("HERO_SH_STREAM") != nullptr && std::string(std::getenv("HERO_SH_STREAM")) == "1");
        put("HERO_SH_STREAM", "0");
        apply_arch_defaults("gfx1151");
        CHECK(std::string(std::getenv("HERO_SH_STREAM")) == "0");
        unset("HERO_SH_STREAM");
        unset("HERO_QFUSE");
        const auto applied = apply_arch_defaults("gfx1151");
        bool sh_set = false;
        for (const auto& n : applied) sh_set = sh_set || n == "HERO_SH_STREAM";
#if defined(_WIN32)
        CHECK(!sh_set);
        CHECK(std::getenv("HERO_SH_STREAM") == nullptr || std::string(std::getenv("HERO_SH_STREAM")).empty());
#else
        CHECK(sh_set);
        CHECK(std::getenv("HERO_SH_STREAM") != nullptr && std::string(std::getenv("HERO_SH_STREAM")) == "1");
#endif
        unset("HERO_SH_STREAM");
        unset("HERO_QFUSE");
        unset("HERO_TSUM");
    }

    unset("HERO_GFX12_DEFAULTS");
    for (const char* a : {"gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() == 9);
        bool attn_lane = false, attn_merge = false, tsum = false, expdec = false;
        for (const auto& kv : t) {
            if (kv.first == "HERO_ATTN_LANECELL") attn_lane = kv.second == "1";
            if (kv.first == "HERO_ATTN_MERGE_V2") attn_merge = kv.second == "1";
            if (kv.first == "HERO_TSUM") tsum = kv.second == "1";
            if (kv.first == "HERO_EXPDEC") expdec = kv.second == "1";
        }
        CHECK(attn_lane && attn_merge && tsum && expdec);
        for (const auto& kv : t) CHECK(kv.first != "HERO_HCD_EXACT");
        for (const auto& kv : t) {
            CHECK(kv.first != "HERO_Q8_PACKED" && kv.first != "HERO_SH_STREAM" && kv.first != "HERO_PF_GEMM" &&
                  kv.first != "HERO_PF_FUSED");
        }
    }
    CHECK(arch_default_env("gfx12010").empty());
    put("HERO_GFX12_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1201").empty());
    unset("HERO_GFX12_DEFAULTS");

    put("HERO_TSUM", "0");
    unset("HERO_QFUSE");
    const auto set = apply_arch_defaults("gfx1151");
    CHECK(std::getenv("HERO_TSUM") != nullptr && std::string(std::getenv("HERO_TSUM")) == "0");
    CHECK(std::getenv("HERO_QFUSE") != nullptr && std::string(std::getenv("HERO_QFUSE")) == "1");
    for (const auto& n : set) CHECK(n != "HERO_TSUM");

    put("HERO_GFX1151_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1151").empty());
    CHECK(apply_arch_defaults("gfx1151").empty());

    CHECK(gfx12_prompt_defaults_on(false));
    CHECK(!gfx12_prompt_defaults_on(true));
#if defined(_WIN32)
    CHECK(!kGfx12PromptDefaultsOn);
#else
    CHECK(kGfx12PromptDefaultsOn);
#endif

    struct Mock { const char* name; const char* gcn; bool integrated; bool expect_on; };
    const Mock mocks[] = {
        {"Radeon 780M (Phoenix, UMA)",          "gfx1103",                 true,  true},
        {"Radeon 780M with feature suffix",     "gfx1103:sramecc-:xnack-", true,  true},
        {"Radeon 890M (Strix Point, UMA)",      "gfx1150",                 true,  true},
        {"Radeon 8060S (Strix Halo, UMA)",      "gfx1151",                 true,  true},
        {"RX 7900 XTX (dGPU)",                  "gfx1100",                 false, false},
        {"RX 7800 XT (dGPU)",                   "gfx1101",                 false, false},
        {"R9700 (dGPU)",                        "gfx1201",                 false, false},
        {"RX 9060 (dGPU)",                      "gfx1200",                 false, false},
        {"RX 6800 (dGPU)",                      "gfx1030",                 false, false},
        {"a gfx1103 reported as a discrete card", "gfx1103",               false, false},
        {"a gfx1151 reported as a discrete card", "gfx1151",               false, false},
        {"Radeon 860M (Krackan, no kernels)",   "gfx1152",                 true,  false},
        {"older iGPU (gfx1036, no kernels)",    "gfx1036",                 true,  false},
        {"an integrated gfx1201 would not get it", "gfx1201",              true,  false},
        {"CUDA (no gcn name)",                  "",                        true,  false},
    };
    unset("HERO_IGPU_DEFAULTS");
    unset("HERO_IGPU_PROMPT_SET");

    CHECK(kIgpuPromptSetDefaultOn);
    CHECK(igpu_prompt_set_enabled("gfx1103", false));
    CHECK(igpu_prompt_set_enabled("gfx1103:sramecc-:xnack-", false));
    CHECK(!igpu_prompt_set_enabled("gfx1103", true));
    for (const char* g : {"gfx1150", "gfx1151", "gfx1100", "gfx1201", "gfx1152", "", "gfx11030"}) CHECK(!igpu_prompt_set_enabled(g, false));
    CHECK(!igpu_prompt_set_enabled(nullptr, false));
    for (const Mock& m : mocks) {
        const bool want = m.expect_on && std::string(m.gcn).rfind("gfx1103", 0) == 0;
#if defined(_WIN32)
        CHECK(igpu_default_env(m.gcn, m.integrated).empty());
#else
        CHECK(igpu_default_env(m.gcn, m.integrated).size() == (want ? 5u : 0u));
#endif
    }
#if !defined(_WIN32)
    for (const char* k : {"HERO_HIP_WMMA", "HERO_PF_GEMM", "HERO_PA_FAST", "HERO_SELECT_WMMA", "HERO_HC_UPMIX"}) unset(k);
    CHECK(apply_arch_defaults("gfx1103", true).size() == 5);
    for (const char* k : {"HERO_HIP_WMMA", "HERO_PF_GEMM", "HERO_PA_FAST", "HERO_SELECT_WMMA", "HERO_HC_UPMIX"}) unset(k);
    CHECK(apply_arch_defaults("gfx1150", true).empty());
    for (const char* k : {"HERO_HIP_WMMA", "HERO_PF_GEMM", "HERO_PA_FAST", "HERO_SELECT_WMMA", "HERO_HC_UPMIX"}) unset(k);
#endif

    put("HERO_IGPU_PROMPT_SET", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1103", false));
    CHECK(igpu_default_env("gfx1103", true).empty());
    unset("HERO_IGPU_PROMPT_SET");
    put("HERO_IGPU_DEFAULTS", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1103", false));
    unset("HERO_IGPU_DEFAULTS");

    put("HERO_IGPU_PROMPT_SET", "1");
    CHECK(igpu_prompt_set_enabled("gfx1150", false));
    put("HERO_IGPU_DEFAULTS", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1150", false));
    unset("HERO_IGPU_DEFAULTS");
    for (const Mock& m : mocks) {
        const auto t = igpu_default_env(m.gcn, m.integrated);
        CHECK(t.empty() == !m.expect_on);
        if (m.expect_on) {
            CHECK(t.size() == 5);
            const char* want[] = {"HERO_HIP_WMMA", "HERO_PF_GEMM", "HERO_PA_FAST", "HERO_SELECT_WMMA", "HERO_HC_UPMIX"};
            for (const char* w : want) {
                bool found = false;
                for (const auto& kv : t) found = found || (kv.first == w && kv.second == "1");
                CHECK(found);
            }
            for (const auto& kv : t) CHECK(kv.first != "HERO_PF_FUSED" && kv.first != "HERO_HC_Q8" && kv.first != "HERO_PF_HCDOWN");
        }
        if (!m.expect_on) std::printf("  (not on) %s\n", m.name);
    }
    CHECK(igpu_default_env(nullptr, true).empty());
    CHECK(igpu_prompt_defaults_arch("gfx1103") && igpu_prompt_defaults_arch("gfx1150") && igpu_prompt_defaults_arch("gfx1151"));
    CHECK(!igpu_prompt_defaults_arch("gfx11030") && !igpu_prompt_defaults_arch("gfx1100") && !igpu_prompt_defaults_arch("gfx1201"));

    CHECK(arch_default_env("gfx1103").empty());

    put("HERO_IGPU_DEFAULTS", "0");
    CHECK(igpu_default_env("gfx1103", true).empty());
    unset("HERO_IGPU_DEFAULTS");
    put("HERO_IGPU_PROMPT_SET", "0");
    CHECK(igpu_default_env("gfx1103", true).empty());
    put("HERO_IGPU_PROMPT_SET", "1");

    const char* five[] = {"HERO_HIP_WMMA", "HERO_PF_GEMM", "HERO_PA_FAST", "HERO_SELECT_WMMA", "HERO_HC_UPMIX"};
    for (const char* k : five) unset(k);
    CHECK(apply_arch_defaults("gfx1100", false).empty());

    const char* g12[] = {"HERO_GDN_HEAD", "HERO_GDN_PP",  "HERO_GDN_CONVL2",    "HERO_GDN_NOY", "HERO_CVEC_FUSE",
                         "HERO_ATTN_LANECELL", "HERO_ATTN_MERGE_V2", "HERO_TSUM", "HERO_EXPDEC"};
    for (const char* k : g12) unset(k);
    const auto g12set = apply_arch_defaults("gfx1201", false);
    CHECK(g12set.size() == 9);
    for (const char* k : g12) {
        CHECK(std::getenv(k) != nullptr);
        CHECK(std::string(std::getenv(k)) == (std::strcmp(k, "HERO_GDN_PP") == 0 ? "2" : "1"));
    }
    CHECK(apply_arch_defaults("gfx1201", false).empty());
    CHECK(apply_arch_defaults("gfx1103", false).empty());
    for (const char* k : five) CHECK(std::getenv(k) == nullptr);
    put("HERO_HC_UPMIX", "0");
    const auto on = apply_arch_defaults("gfx1103", true);
    CHECK(on.size() == 4);
    for (const char* k : {"HERO_HIP_WMMA", "HERO_PF_GEMM", "HERO_PA_FAST", "HERO_SELECT_WMMA"})
        CHECK(std::getenv(k) != nullptr && std::string(std::getenv(k)) == "1");
    CHECK(std::getenv("HERO_HC_UPMIX") != nullptr && std::string(std::getenv("HERO_HC_UPMIX")) == "0");
    for (const char* k : five) unset(k);
    unset("HERO_IGPU_PROMPT_SET");

    CHECK(!kIgpuUmaArenaDefaultOn);
    CHECK(!igpu_uma_arena_default("gfx1103", true, false));

    unset("HERO_UMA_REGISTER");
    CHECK(igpu_uma_arena_default("gfx1103", true, false, true));
    CHECK(igpu_uma_arena_default("gfx1103:sramecc-:xnack-", true, false, true));
    CHECK(!igpu_uma_arena_default("gfx1103", true, true, true));
    CHECK(!igpu_uma_arena_default("gfx1103", false, false, true));
    for (const char* g : {"gfx1150", "gfx1151", "gfx1152", "gfx1100", "gfx1101", "gfx1200", "gfx1201", "gfx1030", "gfx11030", "", "gfx90a"})
        CHECK(!igpu_uma_arena_default(g, true, false, true));

    CHECK(igpu_uma_arena_default("gfx1151", true, true));
    CHECK(igpu_uma_arena_default("gfx1151:sramecc+:xnack-", true, true));
    CHECK(!igpu_uma_arena_default("gfx1151", false, true));
    CHECK(!igpu_uma_arena_default("gfx1151", true, false));
    for (const char* g : {"gfx1150", "gfx1152", "gfx1103", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1030", "", "gfx90a"})
        CHECK(!igpu_uma_arena_default(g, true, true));
    CHECK(!igpu_uma_arena_default(nullptr, true, true));
    put("HERO_UMA_REGISTER", "1");
    CHECK(!igpu_uma_arena_default("gfx1151", true, true));
    unset("HERO_UMA_REGISTER");
    CHECK(!igpu_uma_arena_default(nullptr, true, false, true));
    put("HERO_UMA_REGISTER", "1");
    CHECK(!igpu_uma_arena_default("gfx1103", true, false, true));
    unset("HERO_UMA_REGISTER");

    {
        const double GiB = 1073741824.0;
        using namespace hero;
        CHECK(is_026_token("026") && is_026_token("0.2.6") && is_026_token("v0.2.6"));
        CHECK(!is_026_token(nullptr) && !is_026_token("") && !is_026_token("0") && !is_026_token("027"));

        CHECK(route_prior_default(false, false, 12.0 * GiB, false) == 1.5f);
        CHECK(route_prior_default(false, false, 12.0 * GiB, true) == 0.0f);
        CHECK(route_prior_default(false, false, 8.0 * GiB, true) == 0.0f);

        CHECK(gr_up_wide_default(false, 12, 0));
        CHECK(!gr_up_wide_default(false, 12, 0, true));
        CHECK(!gr_up_wide_default(true, 12, 0));
        CHECK(!gr_up_wide_default(false, 8, 6));
        CHECK(!gr_up_wide_default(false, 12, 1));

        CHECK(mmvq_il_89_default(false, 89));
        CHECK(!mmvq_il_89_default(false, 86) && !mmvq_il_89_default(false, 80) && !mmvq_il_89_default(false, 90) &&
              !mmvq_il_89_default(false, 120) && !mmvq_il_89_default(false, 75) && !mmvq_il_89_default(false, 70) &&
              !mmvq_il_89_default(false, 60) && !mmvq_il_89_default(false, 0));
        CHECK(!mmvq_il_89_default(true, 89));
        CHECK(!mmvq_il_89_default(false, 89, true));
        CHECK(mmvq_il_89_resolve(nullptr, false, 89, false));
        CHECK(!mmvq_il_89_resolve(nullptr, false, 89, true));
        CHECK(!mmvq_il_89_resolve(nullptr, false, 86, false));
        CHECK(!mmvq_il_89_resolve("0", false, 89, false));
        CHECK(mmvq_il_89_resolve("1", false, 89, true));
        CHECK(mmvq_il_89_resolve("1", false, 86, false));
        CHECK(mmvq_il_89_resolve("", false, 89, false) && !mmvq_il_89_resolve("", false, 89, true));

        CHECK(sm80_default_on(nullptr, false) && !sm80_default_on(nullptr, true));
        CHECK(!sm80_default_on("0", false) && sm80_default_on("1", true));
        CHECK(sm80_default_on("", false) && !sm80_default_on("", true));

        CHECK(gr_v3_default(false, 12, 0, false, 72.0 * GiB, false));
        CHECK(!gr_v3_default(false, 12, 0, false, 72.0 * GiB, true));
        CHECK(prompt_attn_imma_default(false, 86, false));
        CHECK(!prompt_attn_imma_default(false, 86, true));
        CHECK(!prompt_attn_imma_default(false, 120, true));

        {
            const auto t26 = hero::core::arch_default_env("gfx1201", true);
            const auto t27 = hero::core::arch_default_env("gfx1201", false);
            auto has = [](const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
                for (const auto& kv : t) if (kv.first == k) return true;
                return false;
            };
            CHECK(t26.size() == 5 && t27.size() == 9);
            CHECK(has(t26, "HERO_GDN_HEAD") && has(t26, "HERO_CVEC_FUSE"));
            CHECK(!has(t26, "HERO_ATTN_LANECELL") && !has(t26, "HERO_ATTN_MERGE_V2") && !has(t26, "HERO_TSUM") && !has(t26, "HERO_EXPDEC"));
            CHECK(has(t27, "HERO_ATTN_LANECELL") && has(t27, "HERO_ATTN_MERGE_V2") && has(t27, "HERO_TSUM") && has(t27, "HERO_EXPDEC"));
            CHECK(hero::core::arch_default_env("gfx1200", true).size() == 5);
            CHECK(hero::core::arch_default_env("gfx1151", true) == hero::core::arch_default_env("gfx1151", false));
            CHECK(hero::core::arch_default_env("gfx1100", true).empty() && hero::core::arch_default_env("gfx1100", false).empty());
        }

        CHECK(pcie_start_frac(false, true, true, false, false) == 0.15);
        CHECK(pcie_start_frac(false, true, true, false, true) == 0.55);
        CHECK(pcie_start_frac(false, true, true, true, false) == 0.55);
        CHECK(pcie_start_frac(false, true, false, false, false) == 0.55);
        CHECK(pcie_start_frac(true, true, true, false, true) == 0.25);
        CHECK(pcie_start_frac(true, true, true, false, false) == 0.25);
        CHECK(pcie_start_frac(false, false, true, false, true) == 0.2);
        CHECK(pcie_start_frac(false, false, true, false, false) == 0.2);
    }
    std::printf(fails ? "arch_defaults_test: %d FAILED\n" : "arch_defaults_test: OK\n", fails);

    {
        const double GiB = 1073741824.0;
        using namespace hero;

        CHECK(route_prior_default(false, false, 11.9 * GiB) == 1.5f);
        CHECK(route_prior_default(false, false, 12.0 * GiB) == 1.5f);
        CHECK(route_prior_default(false, false, 8.0 * GiB) == 1.5f);
        CHECK(route_prior_default(false, false, 13.0 * GiB) == 1.5f);
        CHECK(route_prior_default(false, false, 12.0 * GiB) == hero::kRoutePriorSmallCard);
        CHECK(route_prior_default(false, false, 13.5 * GiB) == 0.0f);
        CHECK(route_prior_default(false, false, 15.7 * GiB) == 0.0f);
        CHECK(route_prior_default(false, false, 72.0 * GiB) == 0.0f);
        CHECK(route_prior_default(true, false, 12.0 * GiB) == 0.0f);
        CHECK(route_prior_default(true, true, 12.0 * GiB) == 0.0f);
        CHECK(route_prior_default(false, true, 8.0 * GiB) == 0.0f);
        CHECK(route_prior_default(false, false, 0.0) == 0.0f);

        CHECK(gr_v3_default(false, 12, 0, false, 72.0 * GiB));
        CHECK(gr_v3_default(false, 12, 0, false, 31.4 * GiB));
        CHECK(!gr_v3_default(false, 12, 0, false, 11.9 * GiB));
        CHECK(gr_v3_default(false, 12, 0, false, 15.6 * GiB));
        CHECK(!gr_v3_default(false, 8, 6, false, 15.7 * GiB));
        CHECK(!gr_v3_default(false, 8, 6, false, 72.0 * GiB));
        CHECK(!gr_v3_default(false, 8, 9, false, 24.0 * GiB));
        CHECK(!gr_v3_default(false, 12, 1, false, 128.0 * GiB));
        CHECK(!gr_v3_default(false, 12, 0, true, 128.0 * GiB));
        CHECK(!gr_v3_default(true, 12, 0, false, 32.0 * GiB));
        CHECK(!gr_v3_default(false, 6, 0, false, 16.0 * GiB));
    }
    {
        using namespace hero;

        CHECK(prompt_attn_imma_default(false, 120));
        CHECK(prompt_attn_imma_default(false, 86));
        CHECK(prompt_attn_imma_default(false, 80));
        CHECK(prompt_attn_imma_default(false, 89));
        CHECK(!prompt_attn_imma_default(false, 75));
        CHECK(!prompt_attn_imma_default(false, 70));
        CHECK(!prompt_attn_imma_default(false, 60));
        CHECK(!prompt_attn_imma_default(true, 120));
    }
    {
        using namespace hero;

        CHECK(prefill_layer_major_default(false, 2));
        CHECK(prefill_layer_major_default(false, 4));
        CHECK(!prefill_layer_major_default(false, 1));
        CHECK(!prefill_layer_major_default(false, 0));
        CHECK(!prefill_layer_major_default(true, 2));
        CHECK(!prefill_layer_major_default(false, 2, true));
        CHECK(!prefill_layer_major_default(true, 1, true));

        CHECK(!prefill_layer_major_resolve("0", false, 2));
        CHECK(prefill_layer_major_resolve("1", false, 1));
        CHECK(prefill_layer_major_resolve("1", false, 2, true));
        CHECK(!prefill_layer_major_resolve("0", false, 2, false));
        CHECK(!prefill_layer_major_resolve("0", true, 2));
        CHECK(prefill_layer_major_resolve("2", false, 1));
        CHECK(!prefill_layer_major_resolve("off", false, 2));

        CHECK(prefill_layer_major_resolve(nullptr, false, 2));
        CHECK(prefill_layer_major_resolve("", false, 2));
        CHECK(!prefill_layer_major_resolve(nullptr, false, 1));
        CHECK(!prefill_layer_major_resolve(nullptr, false, 2, true));
        CHECK(!prefill_layer_major_resolve(nullptr, true, 2));
    }
    return fails ? 1 : 0;
}
