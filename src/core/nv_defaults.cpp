#include "hero/core/nv_defaults.hpp"

#include "hero/core/defaults_026.hpp"
#include "hero/core/emulate.hpp"

#include <cstdio>
#include <cstdlib>

namespace hero::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, hero::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    const int mj = hero::cc_major_of(major), mn = hero::cc_minor_of(minor);
    if (mj == 8 && mn == 6) {
        if (off("HERO_SM86_PERF")) return t;
        t = {

            {"HERO_ADAPT_NOWAIT", "1"},
            {"HERO_ADAPT_LAG", "2"},
            {"HERO_CPU_IQ_ALL_EXACT1", "1"},
            {"HERO_SIDE_MIXER", "2"},
            {"HERO_ATTN_DAILY", "1"},
            {"HERO_GR_UP75", "1"},
            {"HERO_GU_SWIGLU", "1"},
            {"HERO_QSA_ROWS", "1"},
            {"HERO_B6_MMVQ_ROWS", "1"},
        };
    } else if (mj == 6 && mn == 0) {
        if (off("HERO_SM60_PERF")) return t;
        t = {

            {"HERO_ADAPT_NOWAIT", "1"},
            {"HERO_ADAPT_LAG", "2"},
            {"HERO_SIDE_MIXER", "2"},
            {"HERO_FUSE_WAIT", "2"},
            {"HERO_B6_MMVQ_ROWS", "1"},
            {"HERO_FUSE_DECODE", "1"},
            {"HERO_GR_UP75", "1"},
        };
    } else if (mj == 12 && mn == 1) {

        if (off("HERO_SM121_PERF") || defaults026) return t;
        t = {

            {"HERO_PF_FUSED", "1"},

            {"HERO_PREFILL_NVFP4", "w4a4"},

            {"HERO_HC_UPMIX", "1"},

            {"HERO_SPEC_COST", "1"},
        };
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor) {
    const int mj = hero::cc_major_of(major), mn = hero::cc_minor_of(minor);
    std::vector<std::string> set;
    for (const auto& kv : nv_default_env(major, minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const bool sm86 = mj == 8;
        const bool sm121 = mj == 12 && mn == 1;

        std::fprintf(stderr, "hero: %s: %zu %sspeed switches on by default (%s=0 turns them off%s; a switch you set is kept): ",
                     sm86 ? "sm_86 (Ampere)" : sm121 ? "sm_121 (GB10)" : "sm_60 (Pascal)", set.size(), sm121 ? "" : "exact ",
                     sm86 ? "HERO_SM86_PERF" : sm121 ? "HERO_SM121_PERF" : "HERO_SM60_PERF",
                     sm121 ? ", as does HERO_DEFAULTS=026" : "");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int mj = hero::cc_major_of(major), mn = hero::cc_minor_of(minor);

    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (const char* v = std::getenv("HERO_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("HERO_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"HERO_SPEC_ADAPT_EVERY", "2"}, {"HERO_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(p.first, p.second);
#else
        setenv(p.first, p.second, 0);
#endif
    }
}

}
