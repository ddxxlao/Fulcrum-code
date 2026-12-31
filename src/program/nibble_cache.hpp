#pragma once

#include "hero/core/expert_cache.hpp"
#include "hero/core/on_device.hpp"
#include "hero/core/expert_nibble.hpp"
#include "hero/core/dma_batch.hpp"
#include "hero/program/options.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <chrono>
#include <vector>

namespace hero::program {

inline uint64_t nibble_max_slot_bytes() {
    const auto& lay = hero::kernels::cpu::expert_layout();
    uint64_t m = lay.max_blob;
    if (hero::core::nibble::any_on())
        for (int64_t l = 0; l < lay.n_layers; ++l) m = std::max<uint64_t>(m, hero::core::nibble::slot_bytes(l));
    return m;
}

#if HERO_EXPERT_NIBBLE_BUILT

struct NibbleCache {
    static constexpr int64_t kBatch = 64;
    struct Pending { int32_t expert, slot; const uint8_t* blob; };
    struct Batch { int32_t layer; int64_t at, n; };
    hero::core::ExpertCache* cache = nullptr;
    int dev = 0;
    std::vector<std::vector<Pending>> pending;
    std::vector<Batch> batches;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<int32_t> slots;
    unsigned long long* h_ptrs = nullptr;
    unsigned long long* d_ptrs = nullptr;
    unsigned long long* d_ref = nullptr;
    unsigned long long* d_now = nullptr;
    unsigned long long* d_bad = nullptr;
    uint8_t* staging = nullptr;
    uint64_t raw_max = 0;
    cudaStream_t stream = nullptr;
    int64_t cap = 0, n = 0;
    double seconds = 0;

    bool active() const { return cache != nullptr; }

    static std::string cuda_fail(const char* what, cudaError_t e) { return std::string(what) + ": " + cudaGetErrorString(e); }

    bool begin(hero::core::ExpertCache& c, int64_t want, std::string& err) {
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        cache = &c;
        cap = want > 0 ? want : 1;
        const auto& lay = hero::kernels::cpu::expert_layout();
        pending.assign((size_t) lay.n_layers, {});
        for (int64_t l = 0; l < lay.n_layers; ++l)
            if (hero::core::nibble::layer(l).on) raw_max = std::max<uint64_t>(raw_max, hero::core::nibble::layer(l).raw_bytes);
        cudaError_t e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaMallocHost((void**) &h_ptrs, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_ptrs, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_ref, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_now, (size_t) cap * 8);
        if (e == cudaSuccess) e = cudaMalloc((void**) &d_bad, (size_t) lay.n_layers * 8);
        if (e == cudaSuccess) e = cudaMemsetAsync(d_bad, 0, (size_t) lay.n_layers * 8, stream);
        if (e == cudaSuccess) e = cudaMalloc((void**) &staging, (size_t) ((uint64_t) kBatch * raw_max));
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill's buffers", e);
            return false;
        }
        if (const int rc = hero::core::nibble::prepare((void*) stream); rc != 0) {
            err = std::string("the 4-bit fill's GGUF codebooks: ") +
                  (rc == (int) cudaErrorInvalidValue ? "a grid entry is not unique" : cudaGetErrorString((cudaError_t) rc));
            return false;
        }
        return true;
    }

    bool add(int32_t layer, int32_t expert, int32_t slot, const uint8_t* blob, std::string& err) {
        auto& q = pending[(size_t) layer];
        q.push_back({expert, slot, blob});
        return (int64_t) q.size() < kBatch || flush(layer, err);
    }

    bool flush(int32_t layer, std::string& err) {
        auto& q = pending[(size_t) layer];
        if (q.empty()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const hero::core::nibble::LayerVram& L = hero::core::nibble::layer(layer);
        const int64_t k = (int64_t) q.size();
        if (n + k > cap) {
            err = "the 4-bit fill was given more converted pairs than it counted";
            return false;
        }
        cudaError_t e = cudaSuccess;
        for (int64_t i = 0; i < k && e == cudaSuccess; ++i) {
            uint8_t* dst = cache->device_slot(q[(size_t) i].slot);
            if (dst == nullptr || cache->slot_room(q[(size_t) i].slot) < L.hashed) {
                err = "the 4-bit fill: slot " + std::to_string(q[(size_t) i].slot) +
                      (dst == nullptr ? " is outside the cache" : " is smaller than a 4-bit slot");
                return false;
            }
            h_ptrs[n + i] = (unsigned long long) (uintptr_t) dst;
            e = cudaMemcpyAsync(staging + (uint64_t) i * L.raw_bytes, q[(size_t) i].blob, (size_t) L.raw_bytes,
                                cudaMemcpyHostToDevice, stream);
        }
        if (e == cudaSuccess) e = cudaMemcpyAsync(d_ptrs + n, h_ptrs + n, (size_t) k * 8, cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill's copies in", e);
            return false;
        }
        auto m2 = [&](const char* what, int rc) -> bool {
            if (rc == 0) return true;
            err = std::string("the 4-bit ") + what + ": " + cudaGetErrorString((cudaError_t) rc);
            return false;
        };
        if (!m2("transcoder", hero::core::nibble::transcode(L, staging, k, d_ptrs + n, d_bad + layer, (void*) stream))) return false;
        for (int64_t i = 0; i < k && e == cudaSuccess; ++i)
            e = cudaMemcpyAsync((uint8_t*) (uintptr_t) h_ptrs[n + i] + hero::core::nibble::kDownOff,
                                staging + (uint64_t) i * L.raw_bytes + L.raw_down_off, (size_t) L.down_bytes,
                                cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill's down rows", e);
            return false;
        }
        if (!m2("GGUF check", hero::core::nibble::check_gguf(L, staging, k, d_ptrs + n, d_bad + layer, (void*) stream))) return false;
        if (!m2("slot hash", hero::core::nibble::hash_slots(L, d_ptrs + n, k, d_ref + n, (void*) stream))) return false;

        for (const Pending& p : q) {
            pairs.emplace_back(layer, p.expert);
            slots.push_back(p.slot);
        }
        batches.push_back({layer, n, k});
        n += k;
        q.clear();
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool finish(std::string& err) {
        for (int32_t l = 0; l < (int32_t) pending.size(); ++l)
            if (!flush(l, err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t e = cudaStreamSynchronize(stream);
        std::vector<unsigned long long> bad(pending.size(), 0);
        if (e == cudaSuccess) e = cudaMemcpy(bad.data(), d_bad, bad.size() * 8, cudaMemcpyDeviceToHost);
        if (staging != nullptr) (void) cudaFree(staging);
        staging = nullptr;
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit fill", e);
            return false;
        }
        for (size_t l = 0; l < bad.size(); ++l)
            if (bad[l] != 0) {
                char b[192];
                std::snprintf(b, sizeof b, "%slayer %zu (%s): %llu items or words do not round-trip", err.empty() ? "" : "; ",
                              l, hero::core::nibble::fmt_name(hero::core::nibble::layer((int64_t) l).gu_type), bad[l]);
                err += b;
            }
        if (!err.empty()) {
            err += " - the 4-bit code does not hold these weights (HERO_EXPERT_NIBBLE_SKIP=<layers> keeps a layer's "
                   "GGUF blocks)";
            return false;
        }
        return true;
    }

    bool check(int32_t layer, int32_t expert, const uint8_t* raw, std::string& err) const {
        int64_t at = -1;
        for (size_t i = 0; i < pairs.size() && at < 0; ++i)
            if (pairs[i].first == layer && pairs[i].second == expert) at = (int64_t) i;
        if (at < 0 || raw == nullptr) {
            err = "the 4-bit check: no converted slot or no GGUF blob for layer " + std::to_string(layer) + " expert " +
                  std::to_string(expert);
            return false;
        }
        const hero::core::nibble::LayerVram& L = hero::core::nibble::layer(layer);
        std::vector<uint8_t> got((size_t) L.hashed);
        unsigned long long h = 0;
        cudaError_t e = cudaMemcpy(got.data(), cache->device_slot(slots[(size_t) at]), got.size(), cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) e = cudaMemcpy(&h, d_ref + at, 8, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            err = cuda_fail("the 4-bit check's read back", e);
            return false;
        }
        const char* why = hero::core::nibble::hash_host(got.data(), L.hashed) != h ? "the device slot hash differs from the host reference"
                        : std::memcmp(got.data() + hero::core::nibble::kDownOff, raw + L.raw_down_off, (size_t) L.down_bytes) != 0
                            ? "the down rows differ from the GGUF blob's"
                            : nullptr;
        if (why != nullptr) {
            err = "layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " (" + hero::core::nibble::fmt_name(L.gu_type) +
                  "): " + why;
            return false;
        }
        return true;
    }

    bool recheck(std::string& err, int64_t& bad_layer) {
        bad_layer = -1;
        if (n == 0) return true;
        const hero::core::OnDevice on(dev);
        for (const Batch& b : batches) {
            const int rc = hero::core::nibble::hash_slots(hero::core::nibble::layer(b.layer), d_ptrs + b.at, b.n, d_now + b.at, (void*) stream);
            if (rc != 0) {
                err = cuda_fail("the slot hash", (cudaError_t) rc);
                return false;
            }
        }
        std::vector<unsigned long long> ref((size_t) n), now((size_t) n);
        cudaError_t e = cudaStreamSynchronize(stream);
        if (e == cudaSuccess) e = cudaMemcpy(ref.data(), d_ref, (size_t) n * 8, cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) e = cudaMemcpy(now.data(), d_now, (size_t) n * 8, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            err = cuda_fail("the slot hash read back", e);
            return false;
        }
        for (int64_t i = 0; i < n; ++i)
            if (ref[(size_t) i] != now[(size_t) i]) {
                char b[224];
                std::snprintf(b, sizeof b, "CUDA%d: layer %d expert %d (slot %d) hashes %016llx, %016llx at load", dev,
                              (int) pairs[(size_t) i].first, (int) pairs[(size_t) i].second, (int) slots[(size_t) i],
                              now[(size_t) i], ref[(size_t) i]);
                err = b;
                bad_layer = pairs[(size_t) i].first;
                return false;
            }
        return true;
    }
};
#else

struct NibbleCache {
    int64_t n = 0;
    double seconds = 0;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    bool active() const { return false; }
    bool begin(hero::core::ExpertCache&, int64_t, std::string& err) { err = "the 4-bit slots are not in this build"; return false; }
    bool add(int32_t, int32_t, int32_t, const uint8_t*, std::string& err) { err = "the 4-bit slots are not in this build"; return false; }
    bool finish(std::string&) { return true; }
    bool check(int32_t, int32_t, const uint8_t*, std::string& err) const { err = "the 4-bit slots are not in this build"; return false; }
    bool recheck(std::string&, int64_t& bad_layer) { bad_layer = -1; return true; }
};
#endif

inline std::string nibble_refusal(const Options& o) {
    const hero::core::nibble::Config& c = hero::core::nibble::config();
    if (!c.error.empty()) return c.error;
#if !HERO_EXPERT_NIBBLE_BUILT || !defined(HERO_NATIVE_EXPERTS)
    (void) o;
    return "the 4-bit slots and their kernels are in the CUDA build with HERO_EXPERIMENTAL_SM60 and native experts only";
#else
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return "no CUDA device";
    }
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return "cannot read CUDA" + std::to_string(d) + "'s properties";
        }
        if (p.major != 6 || p.minor != 0)
            return "CUDA" + std::to_string(d) + " (" + p.name + ") is compute capability " + std::to_string(p.major) + "." +
                   std::to_string(p.minor) + ": the 4-bit slots are for compute capability 6.0 (GP100) only";
    }
    if (std::string e = hero::core::nibble::env_conflicts(); !e.empty()) return e;
    if (o.peer_device >= 1) return "--peer-device (its cache holds GGUF blobs)";
    for (size_t r = 0; r < o.expert_cache_remote.size(); ++r)
        if (o.expert_cache_remote[r] > 0 || o.expert_cache_remote_auto[r])
            return "remote expert caches (--expert-cache-device1..3 hold GGUF blobs)";
    if (o.kv_grow) return "--kv-grow (the elastic K/V moves slots at their GGUF size)";
    if (o.vram_elastic) return "--vram-elastic (it refills slots with GGUF blobs)";
    if (o.expert_profile.empty())
        return "no --expert-profile (every expert must be VRAM-resident from the profile fill)";
    if (o.expert_cache == 0) return "--expert-cache 0 (no VRAM slots to convert)";
    return {};
#endif
}

}
