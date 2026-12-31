#pragma once

#include "hero/core/sm75_series.hpp"

namespace hero::core {

inline bool tc_sm75_enabled(int cc_major, int cc_minor) {
    return hero::sm75_switch("HERO_TC_SM75", cc_major, cc_minor);
}

}
