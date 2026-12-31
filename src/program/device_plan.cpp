#include "startup.hpp"
#include "expert_drive.hpp"
#include "hero/core/device.hpp"
#include "hero/core/remote_experts.hpp"
#include "hero/core/arch_defaults.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include <cuda_runtime.h>

namespace hero::program {

static int parse_split(Options& o, DevicePlan& plan) {
    auto& split_at = plan.cuts;
    auto& split_devs = plan.devices;
    auto& split_auto = plan.automatic;
    if (!o.layer_split.empty()) {
        int n_dev = 1;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) n_dev = 1;
        cudaGetLastError();
        auto ints = [](const std::string& str, auto& out) -> bool {
            using V = typename std::decay_t<decltype(out)>::value_type;
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back((V) std::atoll(t.c_str()));
                a = b + 1;
            }
            return !out.empty();
        };
        split_auto = o.layer_split == "auto";
        bool ok = o.serve && (split_auto || ints(o.layer_split, split_at));
        if (ok && !o.split_device.empty()) ok = ints(o.split_device, split_devs);
        else if (ok)
            for (int d = 1; d < n_dev && (split_auto || split_devs.size() < split_at.size()); ++d) split_devs.push_back(d);
        if (ok && !split_auto && split_devs.empty() && split_at.size() == 1) split_devs.push_back(0);
        const bool split_same = ok && plan.same_device();
        if (split_same && o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
            std::fprintf(stderr, "hero serve: conversation parking does not support a layer split on one GPU "
                                 "(--split-device 0); disable parking with --conversation-cache-mib 0\n");
            return 2;
        }
        if (ok && split_auto && split_devs.empty()) {
            std::fprintf(stderr, "hero generate: --layer-split auto: one GPU visible, so no split\n");
            o.layer_split.clear();
            plan.use_primary_only();
        } else if (ok) {
            ok = (split_auto || split_at.size() == split_devs.size()) && split_devs.size() < (size_t) SplitDrive::kMax;
            for (size_t i = 0; ok && i < split_at.size(); ++i) ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && !split_same && i < split_devs.size(); ++i) {
                ok = split_devs[i] > 0 && split_devs[i] < n_dev;
                for (size_t j = 0; ok && j < i; ++j) ok = split_devs[i] != split_devs[j];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "hero generate: --layer-split K[,K2..]|auto needs --serve, rising K from 2, and one "
                                 "distinct GPU per K in --split-device (1..%d; or 0 with one K: the same GPU). K is the "
                                 "FIRST LAYER of each later GPU, not a count of layers per card: \"24,36,42\" for 4 "
                                 "GPUs, not \"24,12,6,6\" (got \"%s\")\n", n_dev - 1, o.layer_split.c_str());
            return 2;
        }
    }
    return 0;
}

static int place_stages(Options& o, DevicePlan& plan) {
    auto& remote_dev = plan.remote;
    const auto& split_devs = plan.devices;
    if (o.expert_profile.empty()) {
        std::fprintf(stderr, "hero generate: a layer split across GPUs needs --expert-profile\n");
        return 2;
    }

    const char* own_env = std::getenv("HERO_SPLIT_OWN");
    if (!o.no_prefill_borrow && !o.split_skip_if_fits && own_env != nullptr && own_env[0] != '0') {
        const char* v = std::string(own_env) == "auto" ? nullptr : own_env;
        bool own = v ? v[0] == '1' : true;

        const int64_t own_chunk = o.prefill_auto || o.prefill_chunk <= 0 ? 2048 : o.prefill_chunk;
        const int64_t reserve_mib = 160 + (own_chunk * 680) / 1024 + 96 * 4;
        std::string why;
        if (!v) {
            std::vector<int> devs = {0};
            for (const int d : split_devs) devs.push_back(d);
            for (const int d : devs) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { cudaGetLastError(); own = false; break; }
                const int64_t total_mib = (int64_t) (prop.totalGlobalMem >> 20);
                if (reserve_mib * 100 > 12 * total_mib) {
                    own = false;
                    why = "CUDA" + std::to_string(d) + " has " + std::to_string(total_mib) + " MiB";
                    break;
                }
            }
        }
        if (own) {
            o.no_prefill_borrow = true;
            plan.own_buffers = true;
            std::fprintf(stderr, "hero generate: layer split: every stage keeps its own prompt buffers (~%lld MiB "
                                 "each, %lld-token chunks)%s\n", (long long) reserve_mib, (long long) own_chunk,
                         v ? " (HERO_SPLIT_OWN=1)" : "");
        } else if (!why.empty()) {
            std::fprintf(stderr, "hero generate: layer split: the prompt paths borrow from the caches (%s)\n",
                         why.c_str());
        }
    }
    int n_vis = 1;
    if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
    cudaGetLastError();
    int next_free = 1;
    for (int r = 0; r < 3; ++r) {
        if (o.expert_cache_remote[(size_t) r] <= 0) continue;
        while (next_free < n_vis &&
               std::find(split_devs.begin(), split_devs.end(), next_free) != split_devs.end()) ++next_free;
        if (next_free >= n_vis) {
            std::fprintf(stderr, "hero generate: --expert-cache-remote with a layer split needs a GPU that runs no "
                                 "stage (%d visible, %zu used by the split)\n", n_vis, split_devs.size() + 1);
            return 2;
        }
        remote_dev[r] = next_free++;
    }
    std::string devs;
    for (const int d : split_devs) devs += (devs.empty() ? "" : ",") + std::to_string(d);
    std::fprintf(stderr, "hero generate: layer split across %zu GPUs: CUDA0, then CUDA%s (split %s)\n",
                 split_devs.size() + 1, devs.c_str(), o.layer_split.c_str());
    return 0;
}

int configure_devices(Options& o, DevicePlan& plan) {
    const int primary_device = [] {
        const char* v = std::getenv("HERO_PRIMARY_DEVICE");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n > 0 ? n : 0;
    }();
    hero::core::set_primary_device(primary_device);
    plan.primary = primary_device;
    auto& remote_dev = plan.remote;
    if (const int code = parse_split(o, plan)) return code;
    if (primary_device != 0 && !o.layer_split.empty()) {
        std::fprintf(stderr, "hero generate: HERO_PRIMARY_DEVICE %d is not supported with a layer split yet\n",
                     primary_device);
        return 2;
    }
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        std::fprintf(stderr, "hero generate: --shared-expert-arena backs the resident arena and cannot be used with --mmap-experts\n");
        return 2;
    }
    if (o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.empty())) {
        std::fprintf(stderr, "hero generate: --resident-cpu-experts requires --mmap-experts and a static --expert-profile\n");
        return 2;
    }
    if (primary_device != 0) {

        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int k = 0;
        for (int d = 0; d < n_vis && k < 3; ++d)
            if (d != primary_device) remote_dev[k++] = d;
        for (; k < 3; ++k) remote_dev[k] = -1;
    }
    if (plan.distributed()) {
        if (int code = place_stages(o, plan)) return code;
    }
#if defined(HERO_USE_HIP)
    {

        std::vector<int> used{primary_device};
        if (plan.distributed()) used.insert(used.end(), plan.devices.begin(), plan.devices.end());
        for (int r = 0; r < 3; ++r)
            if (o.expert_cache_remote[(size_t) r] > 0) used.push_back(remote_dev[r]);
        for (const int d : used) {
            if (const std::string why = hero::core::gpu_arch_problem(d); !why.empty()) {
                std::fprintf(stderr, "hero generate: %s\n", why.c_str());
                return 1;
            }
        }
    }
#endif
    return 0;
}

int activate_devices(const DevicePlan& plan, const Options& o, bool early_remote) {
    const int primary_device = plan.primary;
    const auto& remote_dev = plan.remote;
    std::string err;
    if (primary_device != 0) {
        int n_vis = 0;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || primary_device >= n_vis) {
            cudaGetLastError();
            std::fprintf(stderr, "hero generate: HERO_PRIMARY_DEVICE=%d: no such visible device (%d visible)\n",
                         primary_device, n_vis);
            return 2;
        }
        if (cudaSetDevice(primary_device) != cudaSuccess) {
            std::fprintf(stderr, "hero generate: HERO_PRIMARY_DEVICE=%d: cudaSetDevice failed: %s\n",
                         primary_device, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::fprintf(stderr, "hero generate: primary device from HERO_PRIMARY_DEVICE: CUDA%d\n", primary_device);
    }

    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && (r == 0 || early_remote)) {

        double free_gib = 0;
        if (!hero::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "hero generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }
    return 0;
}

}
