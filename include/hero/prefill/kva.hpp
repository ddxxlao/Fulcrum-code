#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace hero::prefill {

#if defined(HERO_GPU_METAL)
inline constexpr bool kKvaBackend = false;
#else
inline constexpr bool kKvaBackend = true;
#endif

inline constexpr const char* kKvaShapeReason = "this model's shape is not one KVA was measured on";

inline constexpr int64_t kKvaSuffixDefault = 2048;

inline constexpr int64_t kKvaSplitDefault = 36;

struct KvaEngine {
    std::string blocked;
};

inline KvaEngine& kva_engine() {
    static KvaEngine e;
    return e;
}

struct KvaConfig {
    enum class Mode { Identity, Oracle, Linear };
    enum class Only { All, Gdn, Qsa };

    enum class Skip { StateOnly, Moe };

    bool on = false;
    bool explicit_on = false;
    bool capture = false;
    bool capture_fp32 = false;
    bool oracle_fp32 = false;
    bool parity = false;
    bool any_model = false;
    bool draft_floor = false;
    int64_t split = kKvaSplitDefault;
    int64_t suffix_env = 0;
    int64_t min_prompt = 4096;
    Mode mode = Mode::Identity;
    Only only = Only::All;
    Skip skip = Skip::StateOnly;
    std::string oracle_dir;
    std::string capture_dir;
    std::string projector;

    int64_t effective_suffix() const { return suffix_env > 0 ? suffix_env : kKvaSuffixDefault; }

    bool wants_cell_floor(const KvaEngine& e, bool has_drafter) const {
        return kKvaBackend && on && draft_floor && e.blocked.empty() && has_drafter;
    }

    const char* decline(const KvaEngine& e, int64_t pos0, int64_t n, int64_t lb, int64_t le, int64_t n_layers,
                        bool pictures = false, bool taps = false, bool* routine = nullptr,
                        bool unmeasured_shape = false) const {
        if (routine) *routine = false;
        if (!on) return "off (HERO_KVA is not 1)";
        if (capture) return "capture mode";
        if (!e.blocked.empty()) return e.blocked.c_str();
        if (pos0 != 0) {
            if (routine) *routine = true;
            return "a continuation read (pos0 != 0)";
        }
        if (lb != 0 || (le >= 0 && le != n_layers)) return "a layer split (not the whole trunk)";
        if (pictures) return "a prompt with pictures";
        if (taps) return "the DFlash2 drafter reads the late layers' hidden states";
        if (n < min_prompt) {
            if (routine) *routine = true;
            return "the prompt is shorter than HERO_KVA_MIN_PROMPT";
        }
        if (n <= effective_suffix() + 64) {
            if (routine) *routine = true;
            return "the suffix leaves too few positions to approximate";
        }

        if (unmeasured_shape && !any_model) return kKvaShapeReason;
        return nullptr;
    }
};

inline int64_t kva_env_i64(const char* name, int64_t dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return (int64_t) std::atoll(v);
}

inline bool kva_env_flag(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return v[0] != '0';
}

inline KvaConfig kva_config_from_env() {
    KvaConfig k;
    const char* sw = std::getenv("HERO_KVA");
    const bool set = sw != nullptr && *sw != '\0';
    k.on = set && sw[0] != '0';
    k.explicit_on = k.on;
    if (!kKvaBackend) k.on = false;
    k.split = kva_env_i64("HERO_KVA_SPLIT", kKvaSplitDefault);
    k.suffix_env = std::max<int64_t>(0, kva_env_i64("HERO_KVA_SUFFIX", 0));
    k.min_prompt = kva_env_i64("HERO_KVA_MIN_PROMPT", 4096);
    k.parity = kva_env_flag("HERO_KVA_PARITY", false);
    k.draft_floor = kva_env_flag("HERO_KVA_DRAFT_FLOOR", false);
    k.any_model = kva_env_flag("HERO_KVA_ANY_MODEL", false);
    if (const char* d = std::getenv("HERO_KVA_CAPTURE"); d != nullptr && *d != '\0') {
        k.capture = true;
        k.capture_dir = d;
        k.capture_fp32 = kva_env_flag("HERO_KVA_CAPTURE_FP32", false);
    }
    if (const char* d = std::getenv("HERO_KVA_ORACLE"); d != nullptr && *d != '\0') {
        k.oracle_dir = d;
        k.mode = KvaConfig::Mode::Oracle;
        k.oracle_fp32 = kva_env_flag("HERO_KVA_ORACLE_FP32", false);
    }
    if (const char* d = std::getenv("HERO_KVA_PROJECTOR"); d != nullptr && *d != '\0') {
        k.projector = d;
        k.mode = KvaConfig::Mode::Linear;
    }
    if (const char* m = std::getenv("HERO_KVA_MODE"); m != nullptr && *m != '\0') {
        if (std::string(m) == "oracle") k.mode = KvaConfig::Mode::Oracle;
        else if (std::string(m) == "linear") k.mode = KvaConfig::Mode::Linear;
        else k.mode = KvaConfig::Mode::Identity;
    }
    if (const char* sk = std::getenv("HERO_KVA_SKIP"); sk != nullptr && std::string(sk) == "moe") k.skip = KvaConfig::Skip::Moe;
    if (const char* o = std::getenv("HERO_KVA_ONLY"); o != nullptr && *o != '\0') {
        if (std::string(o) == "gdn") k.only = KvaConfig::Only::Gdn;
        else if (std::string(o) == "qsa") k.only = KvaConfig::Only::Qsa;
        else k.only = KvaConfig::Only::All;
    }
    return k;
}

inline const KvaConfig& kva_config() {
    static const KvaConfig c = kva_config_from_env();
    return c;
}

}
