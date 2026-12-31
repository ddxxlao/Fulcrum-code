#include "hero/core/arch_defaults.hpp"
#include "hero/core/defaults_026.hpp"

#include "hero/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hero::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    return arch_default_env(gcn_arch, hero::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026) {
#if defined(_WIN32)
    return arch_default_env(gcn_arch, defaults026, true);
#else
    return arch_default_env(gcn_arch, defaults026, false);
#endif
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (hero::kernels::gfx_arch_is_gfx12(gcn_arch)) {

        const char* off12 = std::getenv("HERO_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
        t = {
            {"HERO_GDN_HEAD", "1"},
            {"HERO_GDN_PP", "2"},
            {"HERO_GDN_CONVL2", "1"},
            {"HERO_GDN_NOY", "1"},
            {"HERO_CVEC_FUSE", "1"},
        };
        if (defaults026) return t;

        t.push_back({"HERO_ATTN_LANECELL", "1"});
        t.push_back({"HERO_ATTN_MERGE_V2", "1"});
        t.push_back({"HERO_TSUM", "1"});
        t.push_back({"HERO_EXPDEC", "1"});
        return t;
    }
    if (!hero::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("HERO_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;

    t = {

        {"HERO_GDN_HEAD", "1"},
        {"HERO_GDN_PP", "2"},
        {"HERO_GDN_CONVL2", "1"},
        {"HERO_GDN_NOY", "1"},
        {"HERO_CVEC_FUSE", "1"},
        {"HERO_HCD_EXACT", "1"},
        {"HERO_PF_PAD", "1"},
        {"HERO_TOPK_REG_MIN_BLOCKS", "4096"},

        {"HERO_Q8_PACKED", "1"},
        {"HERO_Q6_PACKED", "1"},
        {"HERO_MMVF_ROWS", "1"},
        {"HERO_ATTN_LANECELL", "1"},
        {"HERO_EXPERT_V2", "1"},
        {"HERO_TSUM", "1"},
        {"HERO_LFUSE", "1"},
        {"HERO_GDN_SPLIT", "1"},
        {"HERO_QFUSE", "1"},
        {"HERO_PLE_BATCH", "1"},
        {"HERO_SH_STREAM", "1"},
    };

    if (windows && !defaults026) {
        for (auto it = t.begin(); it != t.end(); ++it) {
            if (it->first == "HERO_SH_STREAM") { t.erase(it); break; }
        }
    }
    return t;
}

bool igpu_prompt_defaults_arch(const char* gcn_arch) {
    return hero::kernels::gfx_arch_is(gcn_arch, "gfx1103") || hero::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           hero::kernels::gfx_arch_is(gcn_arch, "gfx1151");
}

bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows) {
    const char* off = std::getenv("HERO_IGPU_DEFAULTS");
    if (off != nullptr && off[0] == '0') return false;
    const char* e = std::getenv("HERO_IGPU_PROMPT_SET");
    if (e != nullptr && e[0] == '1') return true;
    if (e != nullptr && e[0] == '0') return false;
    return kIgpuPromptSetDefaultOn && !windows && hero::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("HERO_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;

    if (windows) return hero::kernels::gfx_arch_is(gcn_arch, "gfx1151");
    return on && hero::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return t;
#if defined(_WIN32)
    const bool win = true;
#else
    const bool win = false;
#endif
    if (!igpu_prompt_set_enabled(gcn_arch, win)) return t;

    t = {
        {"HERO_HIP_WMMA", "1"},
        {"HERO_PF_GEMM", "1"},
        {"HERO_PA_FAST", "1"},
        {"HERO_SELECT_WMMA", "1"},
        {"HERO_HC_UPMIX", "1"},
    };
    return t;
}

static void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated) {
    std::vector<std::string> set;
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const bool g12 = hero::kernels::gfx_arch_is_gfx12(gcn_arch);
        std::fprintf(stderr, "hero: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", set.size(),
                     g12 ? "HERO_GFX12_DEFAULTS" : "HERO_GFX1151_DEFAULTS");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    std::vector<std::string> igpu;
    for (const auto& kv : igpu_default_env(gcn_arch, integrated)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        igpu.push_back(kv.first);
    }
    if (!igpu.empty()) {
        std::fprintf(stderr, "hero: integrated GPU (%s): the matrix-core prompt set is on (1.6x to 2x faster prompts on a "
                             "Radeon 780M, the answers differ in the last bits): ", gcn_arch);
        for (size_t i = 0; i < igpu.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", igpu[i].c_str() + 7);
        std::fprintf(stderr, ".  Turn one off with NAME=0 (for example HERO_HC_UPMIX=0), all of them with HERO_IGPU_PROMPT_SET=0");
#if defined(_WIN32)
        std::fprintf(stderr, ".  Not yet tested on Windows");
#endif
        std::fprintf(stderr, "\n");
        set.insert(set.end(), igpu.begin(), igpu.end());
    }
    return set;
}

}
