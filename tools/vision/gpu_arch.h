#pragma once

#include <cctype>
#include <string>
#include <vector>

inline std::string hero_gfx_in(const std::string& text) {
    for (size_t at = text.find("gfx"); at != std::string::npos; at = text.find("gfx", at + 1)) {
        size_t end = at + 3;
        while (end < text.size() && std::isxdigit((unsigned char) text[end])) ++end;
        if (end > at + 3) return text.substr(at, end - at);
    }
    return "";
}

inline bool hero_arch_listed(const std::string& list, const std::string& arch) {
    if (arch.empty()) return false;
    size_t start = 0;
    while (start <= list.size()) {
        size_t end = list.find_first_of(",; ", start);
        if (end == std::string::npos) end = list.size();
        if (list.compare(start, end - start, arch) == 0 && end - start == arch.size()) return true;
        start = end + 1;
    }
    return false;
}
