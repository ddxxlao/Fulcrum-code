#pragma once

#include "hero/core/expert_cache.hpp"
#include "hero/core/expert_source.hpp"
#include "hero/core/expert_nibble.hpp"
#include "hero/core/conversation_snapshot.hpp"
#include "hero/core/layer.hpp"
#include "hero/core/vmm.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <vector>

namespace hero::program {

class ElasticKV {
    hero::core::ExpertCache& xcache;
    hero::core::ExpertSource* srcp;
    std::vector<int32_t>& host_res;
    int32_t* d_res;
    const std::vector<std::pair<int32_t, int32_t>>& profile;
    const std::vector<float>& usage_;
    const int64_t width_, context_;
    int64_t top_ = 0, lo_ = 0, floor_ = 128, step_ = 8192, cells_ = 0;
    std::vector<hero::core::VmmChunk> spare_;

    int64_t rounded(int64_t count) const { return (count + step_ - 1) / step_ * step_; }

    hero::core::VmmChunk take() {
        if (spare_.empty()) return 0;
        auto chunk = spare_.back();
        spare_.pop_back();
        return chunk;
    }

    void release_spare() {
        for (auto h : spare_) hero::core::vmm_chunk_free(h);
        spare_.clear();
    }

    bool publish() {
        const auto status = cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (status == cudaSuccess) return true;
        std::fprintf(stderr, "hero: the residency table upload failed: %s\n", cudaGetErrorString(status));
        return false;
    }

public:
    int64_t grows = 0, trims = 0, evicted = 0, refilled = 0;

    ElasticKV(hero::core::ExpertCache& cache, hero::core::ExpertSource* source, std::vector<int32_t>& residency,
              int32_t* device, const std::vector<std::pair<int32_t, int32_t>>& ranking,
              const std::vector<float>& usage, int64_t width, int64_t context)
        : xcache(cache), srcp(source), host_res(residency), d_res(device), profile(ranking), usage_(usage),
          width_(width), context_(context) {}
    ElasticKV(const ElasticKV&) = delete;
    ElasticKV& operator=(const ElasticKV&) = delete;
    ~ElasticKV() { release_spare(); }

    bool enabled() const { return top_ > 0; }
    int64_t cells() const { return cells_; }

    void start(int64_t top) {
        if (!hero::core::qsa_kv_elastic() || !xcache.vmm_range() || !d_res || host_res.empty() || !srcp) return;
        if (const char* v = std::getenv("HERO_KV_GROW_FLOOR"); v && std::atoll(v) > 0) floor_ = std::atoll(v);
        if (top <= floor_) return;
        top_ = lo_ = top;
        cells_ = hero::core::qsa_kv_elastic_cells();
        if (const char* v = std::getenv("HERO_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) step_ = std::atoll(v);

        std::fprintf(stderr, "hero generate: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                             "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                     (long long) cells_, (long long) context_,
                     (double) hero::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (double) hero::core::qsa_kv_elastic_full_bytes() / 1073741824.0, (long long) xcache.slots(),
                     (long long) top);
    }

    bool ensure(int64_t cells, const std::function<void()>& quiesce) {
        if (!enabled() || cells <= cells_) return true;
        const int64_t target = std::min(context_, rounded(cells));
        const int64_t need = hero::core::qsa_kv_elastic_need(target);
        if (need == 0) { cells_ = hero::core::qsa_kv_elastic_cells(); return true; }
        quiesce();
        hero::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = hero::core::vmm_granularity();
        std::vector<int32_t> owner;

        std::vector<int32_t> rank;
        std::vector<std::pair<float, int32_t>> cold;
        auto heat = [&](int32_t i) -> float {
            const float u = usage_.empty() ? 0.0f : usage_[(size_t) i];
            return u * 1048576.0f - (float) rank[(size_t) i];
        };
        const auto& lay = hero::kernels::cpu::expert_layout();
        int64_t gave = 0, moved = 0;
        auto freeable = [&]() -> int64_t {
            const int64_t c0 = (int64_t) ((xcache.slot_offset(lo_) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(top_) / G);
            int64_t k = 0;
            for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
            return k;
        };
        while ((int64_t) spare_.size() + freeable() < need && lo_ > floor_) {
            if (owner.empty()) {
                owner.assign((size_t) xcache.slots(), -1);
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
                rank.assign(host_res.size(), (int32_t) profile.size());
                for (size_t r = 0; r < profile.size(); ++r)
                    rank[(size_t) profile[r].first * (size_t) width_ + (size_t) profile[r].second] = (int32_t) r;
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= top_) cold.emplace_back(heat((int32_t) i), (int32_t) i);
                std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            }
            --lo_;
            ++gave;
            if (const int32_t oi = owner[(size_t) lo_]; oi >= 0) {
                const int64_t layer = oi / width_;
                int32_t vi = -1;
                if (!cold.empty() && cold.back().first < heat(oi)) {
                    vi = cold.back().second;
                    const int32_t vs = host_res[(size_t) vi];
                    hero::core::nibble::guard_raw(layer, "the elastic K/V's slot move (kvg_ensure)");
                    if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) < lay.blob_bytes(layer) ||
                        cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) lo_),
                                   (size_t) lay.blob_bytes(layer), cudaMemcpyDeviceToDevice) != cudaSuccess)
                        vi = -1;
                    else {
                        cold.pop_back();
                        host_res[(size_t) oi] = vs;
                        host_res[(size_t) vi] = hero::core::kNotResident;
                        ++moved;
                    }
                }
                if (vi < 0) host_res[(size_t) oi] = hero::core::kNotResident;
                ++evicted;
            }
        }

        if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero: moving experts for the K/V failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        {
            const int64_t c0 = (int64_t) ((xcache.slot_offset(lo_) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(top_) / G);
            for (int64_t c = c0; c < c1; ++c)
                if (r.mapped(c))
                    if (const hero::core::VmmChunk h = r.unmap(c)) spare_.push_back(h);
        }
        if (gave > 0 && !publish()) return false;
        int64_t fresh = 0;
        auto grow_take = [&]() {
            if (spare_.empty()) ++fresh;
            return take();
        };
        bool ok = hero::core::qsa_kv_elastic_grow(target, grow_take);

        if (!ok && hero::core::conversation_park_vram_release_all() > 0) {
            (void) cudaGetLastError();
            ok = hero::core::qsa_kv_elastic_grow(target, grow_take);
        }

        cells_ = hero::core::qsa_kv_elastic_cells();
        ++grows;
        std::fprintf(stderr, "hero: K/V grown to %lld cells (%.2f GiB); the expert cache gave %lld slots for it, "
                             "%lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                     (long long) cells_, (double) hero::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) (lo_ + (xcache.slots() - top_)),
                     (long long) xcache.slots(),
                     fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
        if (!ok)
            std::fprintf(stderr, "hero: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                         cudaGetErrorString(cudaGetLastError()));
        return ok;
    }

    bool trim(int64_t cells, int64_t hold) {
        if (!enabled()) return true;

        const int64_t want = std::max<int64_t>(cells, hold);
        const int64_t target = std::max(step_, rounded(want));
        if (cells_ < target + 2 * step_ || lo_ >= top_) return true;
        hero::core::qsa_kv_elastic_shrink(target, [&](hero::core::VmmChunk h) { spare_.push_back(h); });
        cells_ = hero::core::qsa_kv_elastic_cells();
        hero::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = hero::core::vmm_granularity();
        const int64_t c1 = (int64_t) (xcache.slot_offset(top_) / G);
        {
            const int64_t c0 = (int64_t) (xcache.slot_offset(lo_) / G);
            int64_t cend = c0, need = (int64_t) spare_.size();
            while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
            if (!r.map_range(c0, cend, [&] { return take(); }))
                std::fprintf(stderr, "hero: the expert cache could not take its VRAM back from the K/V\n");
        }
        const int64_t lo0 = lo_;
        while (lo_ < top_) {
            const int64_t a = (int64_t) (xcache.slot_offset(lo_) / G);
            const int64_t b = (int64_t) ((xcache.slot_offset(lo_ + 1) + G - 1) / G);
            bool all = true;
            for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
            if (!all) break;
            ++lo_;
        }

        const auto& lay = hero::kernels::cpu::expert_layout();
        std::vector<std::pair<size_t, int32_t>> filled;
        size_t pi = 0;
        for (int64_t s = lo0; s < lo_; ++s) {
            const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
            for (; pi < profile.size(); ++pi) {
                const int32_t l = profile[pi].first, e = profile[pi].second;
                const size_t i = (size_t) l * (size_t) width_ + (size_t) e;
                if (host_res[i] >= 0 || lay.blob_bytes(l) > room) continue;
                const uint8_t* b = srcp->blob_stable(l, e);
                if (b == nullptr) continue;
                hero::core::nibble::guard_raw(l, "the elastic K/V's refill (kvg_trim)");
                if (cudaMemcpyAsync(xcache.device_slot((int32_t) s), b, (size_t) lay.blob_bytes(l),
                                    cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
                    cudaStreamSynchronize(nullptr);
                    return false;
                }
                filled.emplace_back(i, (int32_t) s);
                ++pi;
                break;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "hero: refilling the expert cache failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        for (const auto& [i, s] : filled) host_res[i] = s;
        refilled += (int64_t) filled.size();

        if (!publish() || cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
        release_spare();
        ++trims;
        std::fprintf(stderr, "hero: K/V trimmed to %lld cells; %lld slots back to the expert cache, refilled from "
                             "the profile\n", (long long) cells_, (long long) (lo_ - lo0));
        return true;
    }
};

}
