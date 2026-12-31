#pragma once

#include "hero/core/conversation_memory.hpp"
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace hero::core { class Verifier; }

namespace hero::program {

struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;
};
struct PlDiag {
    hero::core::Verifier* v[2][2] = {};
    std::atomic<int> a_seq{0}, a_bits{0}, b_bits{0}, d_bits{0}, chain_kind{0}, doomed{0}, ending{0}, chain_live{0};
    std::atomic<long long> iters{0};
};
constexpr int64_t kVramSafeMib =
#ifdef _WIN32
    1024;
#else
    512;
#endif

extern PlDiag g_pl_diag;
extern std::atomic<int64_t> g_req_vram_free_mib;
std::string ram_note(const std::optional<hero::core::HostMemoryReading>& mem);
MemSample mem_sample();
uint64_t file_tier_activity();
std::string stage_text();
#if !defined(_WIN32)
int on_rotational_disk(const std::string& path, std::string& dev);
#endif
double drive_read_gbps(const std::string& path, std::string& why);
void pl_diag_print(std::FILE* f);
bool launch_blocking();
void stall_report(std::FILE* f, uint64_t layers_during);
void mem_mark(const char* where);
void print_startup_gpu_report(const std::vector<int>& devices);

void emit_lp_line(const hero::core::Verifier& ver, int t, int32_t token, int k,
                  const std::vector<int32_t>& allowed);
bool under_wddm();
std::string vram_free_note();
void rss_probe(const char* where);

}
