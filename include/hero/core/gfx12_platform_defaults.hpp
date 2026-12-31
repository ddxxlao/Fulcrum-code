#pragma once

namespace hero::core {

constexpr bool gfx12_prompt_defaults_on(bool windows) noexcept { return !windows; }

#if defined(_WIN32)
inline constexpr bool kGfx12PromptDefaultsOn = gfx12_prompt_defaults_on(true);
#else
inline constexpr bool kGfx12PromptDefaultsOn = gfx12_prompt_defaults_on(false);
#endif

}
