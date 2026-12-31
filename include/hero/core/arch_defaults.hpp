#pragma once

#include <string>
#include <utility>
#include <vector>

namespace hero::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026);

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026, bool windows);
std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch);

bool igpu_prompt_defaults_arch(const char* gcn_arch);

inline constexpr bool kIgpuPromptSetDefaultOn = true;
bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows);

inline constexpr bool kIgpuUmaArenaDefaultOn = false;
bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on = kIgpuUmaArenaDefaultOn);

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated);

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated = false);

}
