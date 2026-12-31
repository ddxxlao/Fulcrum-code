#pragma once

#include <cstddef>
#include <cstdint>

namespace hero::prefill {

inline int copy_event_every_from(int parsed) { return parsed > 1 ? (parsed < 64 ? parsed : 64) : 1; }

inline bool copy_event_due(size_t idx, size_t total, int every) {
    return every <= 1 || (idx + 1) % (size_t) every == 0 || idx + 1 == total;
}

template <class IsRecorded>
inline size_t copy_event_entry(size_t k, size_t recorded, IsRecorded is_recorded) {
    for (size_t r = k; r < recorded; ++r)
        if (is_recorded(r)) return r;
    return recorded - 1;
}

inline bool copy_wait_dedupe_ok(size_t idx, int ring, int group, int rel, int prev_rel) {
    return ring > group && idx > (size_t) ring && rel == prev_rel;
}

}
