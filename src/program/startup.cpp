#include "startup.hpp"
#include "diagnostics.hpp"
#include "hero/core/arch_defaults.hpp"
#include "hero/core/nv_defaults.hpp"
#include "hero/core/coupled_draft.hpp"
#include "hero/core/peer_experts.hpp"
#include "hero/core/uma_cache.hpp"
#include "hero/core/timeline_dispatch.hpp"
#include "hero/kernels/gfx_arch.hpp"
#include "hero/kernels/cpu/pool.hpp"
#include "hero/platform/aux_cpus.hpp"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#if defined(_WIN32)
#include <windows.h>
#endif
#include <cuda_runtime.h>

namespace hero::program {

#if defined(HERO_USE_HIP) && !defined(HERO_HIP_GFX906)

static void prime_hw_queues() {
    const char* env = std::getenv("HERO_HIP_QUEUE_PRIME");
    if (env != nullptr && std::strcmp(env, "0") == 0) return;
    const char* pv = std::getenv("HERO_PRIMARY_DEVICE");
    const int dev = pv != nullptr && std::atoi(pv) > 0 ? std::atoi(pv) : 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || dev >= n_dev) { (void) cudaGetLastError(); return; }
    const char* spec = env != nullptr && env[0] != 0 ? env : nullptr;
    if (spec == nullptr) {
#if defined(_WIN32)
        return;
#else
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !hero::kernels::gfx_arch_is_gfx12(prop.gcnArchName)) {
            (void) cudaGetLastError();
            return;
        }

        const char* cap = std::getenv("GPU_MAX_HW_QUEUES");
        if (cap != nullptr && std::atoi(cap) >= 1 && std::atoi(cap) <= 2) {
            std::fprintf(stderr, "hero generate: GPU queues not primed: GPU_MAX_HW_QUEUES=%s leaves none for the draft stream "
                                 "(HERO_HIP_QUEUE_PRIME=nn primes them anyway)\n", cap);
            return;
        }
        spec = "nn";
#endif
    }
    if (dev != 0 && cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    void* buf = nullptr;
    if (cudaMalloc(&buf, 256) != cudaSuccess) { (void) cudaGetLastError(); return; }
    int lo = 0, hi = 0;
    const bool have_prio = hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess;
    std::vector<cudaStream_t> ss;
    for (const char* c = spec; *c != 0; ++c) {
        cudaStream_t s = nullptr;
        const bool ok = (*c == 'h' && have_prio) ? hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi) == hipSuccess
                                                 : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) continue;
        cudaMemsetAsync(buf, 0, 256, s);
        cudaStreamSynchronize(s);
        ss.push_back(s);
    }
    for (cudaStream_t s : ss) cudaStreamDestroy(s);
    cudaFree(buf);
    (void) cudaGetLastError();
    std::fprintf(stderr, "hero generate: opened %zu GPU queues in a fixed order (HERO_HIP_QUEUE_PRIME=0 turns it off)\n", ss.size());
}
#endif

bool configure_process(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(HERO_USE_HIP) && defined(_WIN32)
    {

        wchar_t exe[MAX_PATH * 2] = {};
        const DWORD n = GetModuleFileNameW(nullptr, exe, (DWORD) (sizeof(exe) / sizeof(exe[0])));
        if (n > 0 && n < sizeof(exe) / sizeof(exe[0])) {
            std::wstring dir(exe, n);
            const size_t cut = dir.find_last_of(L"\\/");
            if (cut != std::wstring::npos) {
                dir.resize(cut);
                dir += L"\\rocm\\bin";
                if (GetFileAttributesW(dir.c_str()) != INVALID_FILE_ATTRIBUTES) SetDllDirectoryW(dir.c_str());
            }
        }
    }
#endif

    for (int i = 1; i < argc && i < 3; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("hero %s\n", HERO_VERSION);
            return false;
        }

        if (std::strcmp(argv[i], "--families") == 0) {
            std::printf("qwen4exp\n");
            return false;
        }
    }
#if (defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)) && !defined(_WIN32)

    if (std::getenv("HERO_ARENA_MMAP") && std::getenv("HERO_ARENA_MMAP")[0] == '1')
        setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);
#endif

    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
    if (launch_blocking())
        std::fprintf(stderr, "warning: CUDA_LAUNCH_BLOCKING=1: the verify windows cannot run with blocking launches, so "
                             "the first one after a prompt hangs until the watchdog ends the engine (#1341). Unset it; "
                             "HERO_PF_STEP_SYNC=1 narrows down a failing prompt step without it\n");

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--gpu") continue;

        const char* envname = "CUDA_VISIBLE_DEVICES";
#if defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)
        envname = "HIP_VISIBLE_DEVICES";
#endif
        const char* prev = std::getenv(envname);
        if (prev && prev[0] && std::string(prev) != argv[i + 1])
            std::fprintf(stderr, "warning: --gpu %s overrides %s=%s from the environment\n", argv[i + 1], envname, prev);
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        _putenv_s(envname, argv[i + 1]);
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
        setenv(envname, argv[i + 1], 1);
#endif
        break;
    }
#if defined(HERO_USE_HIP) && !defined(HERO_HIP_GFX906)
    prime_hw_queues();
#endif
    return true;
}

static int apply_device_defaults([[maybe_unused]] Options& o) {
#if defined(HERO_USE_HIP)
    {

        cudaDeviceProp ad{};
        if (cudaGetDeviceProperties(&ad, 0) == cudaSuccess) {

            bool all_igpu = ad.integrated != 0;
            int ndev = 0;
            if (all_igpu && cudaGetDeviceCount(&ndev) == cudaSuccess) {
                for (int d = 1; d < ndev && d < 64; ++d) {
                    cudaDeviceProp od{};
                    if (cudaGetDeviceProperties(&od, d) != cudaSuccess || od.integrated == 0 ||
                        std::strncmp(od.gcnArchName, ad.gcnArchName, 7) != 0) { all_igpu = false; (void) cudaGetLastError(); break; }
                }
            }
            hero::core::apply_arch_defaults(ad.gcnArchName, all_igpu);
#if defined(_WIN32)
            const bool win_host = true;
#else
            const bool win_host = false;
#endif

            if (hero::core::igpu_uma_arena_default(ad.gcnArchName, all_igpu, win_host))
                hero::core::arena_uma_no_register_flag().store(true);

            if (win_host && all_igpu && o.prefill_auto_bare && o.prefill_auto_cap > 0 && std::strncmp(ad.gcnArchName, "gfx1151", 7) == 0) {
                const char* c1 = std::getenv("HERO_GFX1151_CHUNK");
                const char* d1 = std::getenv("HERO_GFX1151_DEFAULTS");
                if (!(c1 != nullptr && c1[0] == '0') && !(d1 != nullptr && d1[0] == '0')) {
                    o.prefill_auto_cap = 0;
                    o.prefill_chunk = std::max<int64_t>(o.prefill_chunk, 8192);
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
#if !defined(HERO_USE_HIP) && !defined(HERO_GPU_METAL)
    {

        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
            }
            if (same) { hero::core::apply_nv_defaults(m0, n0); hero::core::apply_spec_adapt_default(m0, n0); }
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(HERO_USE_HIP) && !defined(_WIN32)
    if (o.prefill_auto_bare && o.prefill_auto_cap == 0) {

        const char* c0 = std::getenv("HERO_GFX12_CHUNK");
        const char* d0 = std::getenv("HERO_GFX12_DEFAULTS");
        cudaDeviceProp cp{};
        if (!(c0 != nullptr && c0[0] == '0') && !(d0 != nullptr && d0[0] == '0') &&
            cudaGetDeviceProperties(&cp, 0) == cudaSuccess && hero::kernels::gfx_arch_is_gfx12(cp.gcnArchName)) {
            o.prefill_auto_max = 16384;
            o.prefill_chunk = 16384;
            o.prefill_gfx12_16k = true;
            std::fprintf(stderr, "hero generate: gfx12: --prefill auto may take chunks up to 16384 (HERO_GFX12_CHUNK=0 keeps 8192)\n");
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(HERO_HIP_GFX906)
    {

        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess) {
            for (int d = 0; d < n_dev; ++d) {
                cudaDeviceProp wp{};
                if (cudaGetDeviceProperties(&wp, d) == cudaSuccess && wp.warpSize != 64) {
                    std::fprintf(stderr, "hero generate: this engine was built for gfx906 (wave64, HERO_HIP_GFX906), but GPU %d "
                                         "(%s) has %d-lane waves: use the ready-made engine for that card, or hide it "
                                         "(HIP_VISIBLE_DEVICES)\n", d, wp.name, wp.warpSize);
                    return 2;
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
    return 0;
}

static int configure_cpu(const Options& o) {
    {
        std::string hc = o.host_core;
        if (hc.empty())
            if (const char* e = std::getenv("HERO_HOST_CORE")) hc = e;
        if (hc == "last") hero::kernels::cpu::set_host_core(hero::kernels::cpu::HostCore::Last);
        if (hc == "sibling") hero::kernels::cpu::set_host_core(hero::kernels::cpu::HostCore::Sibling);
    }
    {

        std::string pc = o.pool_cores;
        if (pc.empty())
            if (const char* e = std::getenv("HERO_POOL_CORES")) pc = e;
        if (!pc.empty()) {
            std::vector<int> cpus;
            std::string perr;
            if (hero::kernels::cpu::parse_pool_cores(pc, cpus, perr)) hero::kernels::cpu::set_pool_cores(cpus);
            else std::fprintf(stderr, "hero generate: --pool-cores: %s; the pool uses its default placement\n", perr.c_str());
        }
    }
    {

        std::string ac = o.aux_cpus;
        if (ac.empty())
            if (const char* e = std::getenv("HERO_AUX_CPUS")) ac = e;
        std::string aerr;
        if (!hero::aux_cpus::configure(ac, aerr)) {
            std::fprintf(stderr, "hero generate: HERO_AUX_CPUS: %s\n", aerr.c_str());
            return 2;
        }
    }
    return 0;
}

static int configure_memory(const Options& o) {
    {
        int64_t mib = o.memory_limit_mib;
        if (mib < 0) {
            const char* env = std::getenv("HERO_MEMORY_LIMIT_MIB");
            if (env != nullptr && env[0] != '\0') {
                const size_t len = std::strlen(env);
                const auto parsed = std::from_chars(env, env + len, mib);
                if (parsed.ec != std::errc{} || parsed.ptr != env + len || mib < 0 || mib > INT64_MAX / (1024 * 1024)) {
                    std::fprintf(stderr, "HERO_MEMORY_LIMIT_MIB needs a nonnegative integer within range (got \"%s\")\n", env);
                    return 2;
                }
            } else mib = 0;
        }
        hero::core::set_memory_limit_bytes((uint64_t) mib << 20);
        if (o.serve || mib > 0) {
            constexpr double GiB = 1073741824.0;
            const auto mem = hero::core::sample_host_memory();
            if (!mem) {
                std::fprintf(stderr, "hero generate: memory guard: the available RAM cannot be read; parking and session "
                                     "save/restore are refused\n");
            } else {
                std::fprintf(stderr, "hero generate: memory guard: limit %.1f GiB (source: %s), current %.1f GiB, "
                                     "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB%s), "
                                     "floor %lld MiB\n",
                             (double) mem->limit / GiB, hero::core::memory_source_name(mem->source),
                             (double) mem->current / GiB, (double) mem->credit / GiB, (double) mem->available / GiB,
                             (double) mem->mem_available / GiB,
                             mib > 0 ? (", --memory-limit-mib " + std::to_string((long long) mib)).c_str() : "",
                             (long long) o.conversation_cache_min_free_mib);
            }
        }
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        std::fprintf(stderr, "hero serve: warning: conversation caching is disabled by %s\n",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    return 0;
}

int configure_runtime(Options& o) {
    if (const int code = apply_device_defaults(o)) return code;
    hero::core::set_coupled_draft(o.coupled_draft);
    if (const int code = configure_cpu(o)) return code;
    hero::core::set_peer_portable(o.peer_device >= 1);
    return configure_memory(o);
}

int configure_timeline(Options& o, hero::core::TimelineDispatch& timeline, const char* profile_text, const char* trace_path) {
    if (!profile_text && (trace_path || std::getenv("FULCRUM_SLOTS") || std::getenv("FULCRUM_STAGE") || std::getenv("FULCRUM_CACHE"))) {
        std::fprintf(stderr, "hero: FULCRUM_TRACE, FULCRUM_SLOTS, FULCRUM_CACHE and FULCRUM_STAGE require FULCRUM_PROFILE\n");
        return 2;
    }
    if (profile_text) {
        if (const char* error = timeline.configure(profile_text)) {
            std::fprintf(stderr, "hero: %s\n", error);
            return 2;
        }
        auto enabled = [](const char* key) {
            const char* value = std::getenv(key);
            return value && std::atof(value) != 0;
        };
        const char* hero = std::getenv("HERO");
        if ((hero && std::strcmp(hero, "0") == 0) || o.pcie_frac >= 0.0 ||
            (o.pcie_mode != "auto" && o.pcie_mode != "dma") || enabled("HERO_PCIE_MIN1") ||
            enabled("HERO_PCIE_BALANCE") || enabled("HERO_CONTENTION") || enabled("HERO_ROUTE_TAIL_SKIP") ||
            enabled("HERO_ROUTE_RESIDENT") || enabled("HERO_FS_SLOTS") || enabled("HERO_VERIFY_DEVICE_PLAN")) {
            std::fprintf(stderr, "hero: FULCRUM_PROFILE requires DMA with no PCIe, routing or scheduler overrides\n");
            return 2;
        }
        if (timeline.lfu) {
            const char* cycle = std::getenv("HERO_SPEC_T_CYCLE");
            if (o.serve || o.resident_cpu_experts || !o.shared_expert_arena.empty() || !o.mtp.empty() ||
                (cycle && std::strcmp(cycle, "1") != 0) || enabled("HERO_ADAPT_CHECKRES")) {
                std::fprintf(stderr, "hero: LFU requires single-request, single-token decode with mapped experts. "
                                     "Use FULCRUM_CACHE=ranked for other modes.\n");
                return 2;
            }
            o.mmap_experts = true;
            o.adapt_swaps = 0;
            o.suffix_draft = 0;
            o.lookup_chain = 0;
            if (o.spec == 0) o.spec = 2;
        }
        if (o.batch || !o.layer_split.empty() || o.peer_device >= 0 || o.remote_expert_opt ||
            std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(), [](int n) { return n != 0; }) ||
            o.spec < 2 || o.spec_split || o.no_pool || o.no_capture || o.no_token_graph || o.graph_only ||
            o.gpu_only_full || o.expert_profile.empty() || o.expert_cache == 0) {
            std::fprintf(stderr, "hero: FULCRUM_PROFILE requires one GPU, an expert profile and cache, "
                                 "and host-planned --spec >= 2 without --batch or --spec-split\n");
            return 2;
        }
        o.pcie_mode = "dma";
        o.pcie_frac = 0.0;
    }
    return 0;
}

}
