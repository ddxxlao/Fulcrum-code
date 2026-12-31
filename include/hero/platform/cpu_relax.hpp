#pragma once

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define HERO_X86 1

#define hero_cpu_pause() _mm_pause()
#define hero_store_fence() _mm_sfence()
#define hero_load_fence() ((void) 0)
#elif defined(__aarch64__)
inline void hero_cpu_pause() { __asm__ __volatile__("yield" ::: "memory"); }
#if defined(__APPLE__)
inline void hero_store_fence() { __asm__ __volatile__("dmb ishst" ::: "memory"); }
#define hero_load_fence() ((void) 0)
#else
inline void hero_store_fence() { __asm__ __volatile__("dmb oshst" ::: "memory"); }

inline void hero_load_fence() { __asm__ __volatile__("dmb ishld" ::: "memory"); }
#endif
#else
#include <atomic>
inline void hero_cpu_pause() {}
inline void hero_store_fence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void hero_load_fence() { std::atomic_thread_fence(std::memory_order_acquire); }
#endif
