#pragma once

#include <string>
#include <utility>
#include <vector>

namespace hero::core {

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor);

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026);

std::vector<std::string> apply_nv_defaults(int major, int minor);

}

namespace hero::core {

void apply_spec_adapt_default(int major, int minor);

}
