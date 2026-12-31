#pragma once

#include "hero/core/verify.hpp"
#include "hero/core/on_device.hpp"
#include "hero/core/progress.hpp"
#include "hero/kernels/qsa_select.hpp"
#include "hero/platform/cpu_relax.hpp"
#include <cstdlib>
#include <cstring>

namespace hero::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
inline bool select_long_on() {
    static const bool on = [] {
        const char* v = std::getenv("HERO_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        if (hero::kernels::qsa_topk_multi_scratch_ints(1) <= 0) {
            std::fprintf(stderr, "hero verify: HERO_SELECT_LONG=1 needs the CUDA build with HERO_EXPERIMENTAL_SM60; "
                                 "ignored\n");
            return false;
        }
        return true;
    }();
    return on;
}

inline int64_t select_long_at() {
    static const int64_t at = [] {
        const char* v = std::getenv("HERO_SELECT_LONG_AT");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) 65536;
    }();
    return at;
}

[[maybe_unused]] inline bool graph_prio_on() {
#if defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906) || defined(HERO_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("HERO_GRAPH_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#endif
}

inline bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
inline const bool g_trace = env_on("HERO_VERIFY_TRACE");
inline const bool g_batch_self_commit = env_on("HERO_BATCH_SELF_COMMIT");
inline bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
inline bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}

}
