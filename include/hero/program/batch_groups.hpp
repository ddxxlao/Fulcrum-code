#pragma once

#include <cstdlib>

namespace hero::program::batch_groups {

inline int pipe_adapt_every(const char* value) {
    if (value == nullptr) return 0;
    const int n = std::atoi(value);
    return n > 0 ? n : 0;
}

struct PipeAdapt {
    int every = 0;
    bool tier_on = false;
    bool async_tier = false;
    bool prompt_read = false;
    bool swaps_pending = false;
    long long windows = 0;
    long long last = 0;
};

inline bool pipe_adapt_due(const PipeAdapt& p) {
    return p.every > 0 && p.tier_on && !p.async_tier && !p.prompt_read && !p.swaps_pending && p.windows - p.last >= p.every;
}

enum class Serial { None, BatchMtp, AdaptAsync, TwoCardsSerialFaster };

struct Input {
    bool set = false;
    bool auto_given = false;
    int given = 1;
    int batch = 0;
    int later_stages = 0;
    bool batch_mtp = false;
    bool adapt_async = false;
    bool mtp_serial = false;
    bool nv_serial_faster = false;
    bool mtp_piped = false;
};

struct Result {
    int groups = 1;
    bool from_auto = false;
    Serial serial = Serial::None;
    int would_be = 1;
    bool mtp_dropped = false;
    bool mtp_piped = false;
};

inline bool nv_serial_wanted(const char* env_value, bool defaults_026) {
    if (env_value != nullptr && env_value[0] != '\0') return env_value[0] != '0';
    return defaults_026;
}

inline int auto_groups(int later_stages, int batch) {
    int best = 1;
    if (later_stages <= 0) return best;
    for (int d = 2; d <= later_stages + 1 && d <= batch; ++d)
        if (batch % d == 0) best = d;
    return best;
}

inline Result resolve(const Input& in) {
    Result r;
    r.groups = in.given;
    r.would_be = in.given;
    const bool defaulted = !in.set && in.later_stages > 0 && in.batch > 1;
    if (in.auto_given || defaulted) {
        r.from_auto = true;
        r.would_be = auto_groups(in.later_stages, in.batch);
        r.groups = r.would_be;
        if (!in.set && r.would_be > 1) {
            if (in.batch_mtp && in.mtp_serial) r.serial = Serial::BatchMtp;
            else if (in.nv_serial_faster && in.later_stages == 1 && !in.batch_mtp && !in.adapt_async) r.serial = Serial::TwoCardsSerialFaster;
            else if (in.adapt_async) r.serial = Serial::AdaptAsync;
            if (r.serial != Serial::None) r.groups = 1;
            r.mtp_dropped = in.batch_mtp && r.serial == Serial::None;
        }
    }

    r.mtp_piped = in.batch_mtp && in.mtp_piped && r.serial == Serial::None && r.groups > 1;
    if (r.mtp_piped) r.mtp_dropped = false;
    return r;
}

inline const char* serial_what(Serial s) {
    return s == Serial::BatchMtp ? "--batch-mtp" : s == Serial::AdaptAsync ? "--adapt-async 1"
         : s == Serial::TwoCardsSerialFaster ? "serial windows (HERO_BATCH_GROUPS_NV_SERIAL=1 or HERO_DEFAULTS=026 asked for them on two NVIDIA cards; --batch-groups auto pipelines)" : "";
}

}
