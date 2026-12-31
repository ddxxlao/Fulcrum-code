#pragma once

#include <string>
#include <vector>

namespace hero::prefill {

inline bool warm_gemm_wanted(const std::vector<std::string>& gcn_archs, const char* env) {
    if (env != nullptr && env[0] == '0') return false;
    if (env != nullptr && env[0] == '1') return true;
    if (gcn_archs.empty()) return true;
    const auto base = [](const std::string& a) { return a.substr(0, a.find(':')); };
    const std::string first = base(gcn_archs.front());
    for (const std::string& a : gcn_archs)
        if (base(a) != first) return false;
    return true;
}

}
