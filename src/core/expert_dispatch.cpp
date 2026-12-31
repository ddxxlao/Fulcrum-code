#include "fulcrum/routing.hpp"
#include "hero/core/expert_source.hpp"
#include "hero/core/timeline_dispatch.hpp"
#include "hero/core/expert_nibble.hpp"
#include "hero/core/foresight_swap.hpp"
#include "hero/core/remote_experts.hpp"
#include "hero/core/peer_experts.hpp"
#include "hero/kernels/cpu/expert_layout.hpp"
#include "hero/kernels/cpu/pool.hpp"
#include "hero/kernels/elementwise.hpp"
#include "hero/kernels/quantize_act.hpp"
#include "hero/kernels/s2_expert_grouped.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hero::core {

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    (void) weights;
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;

    using namespace hero::kernels::cpu;

    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (expert_layout().native) {

        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    act_quant_q8_1(x_f, H, d.act);

    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1;
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {
            d.failed = true;
            d.fail = "a routed expert id is out of range";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            return;
        }
        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {

            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }

        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) ++d.cache_hits;

            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;

        bool remote_owns = false;
        for (int r = 0; r < d.remote_count; ++r) remote_owns |= d.remote[r]->owns(i);
        if (remote_owns) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        ExpertJob& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;
        j.slot = (int) i;
    }

    if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
    else d.pool->run(d.jobs.data(), (int) njobs);
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    ++d.layers;
    d.experts += k;
}

namespace {

constexpr int64_t kMaxWindowEntries = fulcrum::RoutingPlan::capacity;
static_assert(hero::kernels::cpu::MAXT * 10 <= kMaxWindowEntries, "a verify window's entries overflow the tables");

std::atomic<int> g_tail_skip_rank{-1};
}
int tail_skip_rank() {
    int r = g_tail_skip_rank.load(std::memory_order_relaxed);
    if (r < 0) {
        const char* v = std::getenv("HERO_ROUTE_TAIL_SKIP");
        r = v != nullptr ? std::atoi(v) : 0;
        r = r > 0 && r < 10 ? r : 0;
        g_tail_skip_rank.store(r, std::memory_order_relaxed);
    }
    return r;
}
void set_tail_skip_rank(int r) { g_tail_skip_rank.store(r > 0 && r < 10 ? r : 0, std::memory_order_relaxed); }

namespace {
void fail_plan(ExpertDispatch& d, const char* reason) {
    d.failed = true;
    d.fail = reason;
    d.fail_layer = d.layers;
}

void trace_pool(const ExpertDispatch& d, const char* what, long long a = -1) {
    static const bool ptrace = std::getenv("HERO_POOL_TRACE") != nullptr;

    if (ptrace) { std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layers, what, a); std::fflush(stderr); }
}

void plan_routes(ExpertDispatch& d, const int32_t* ids, int64_t n_tok, int64_t k, int32_t* kind,
                 fulcrum::Placement& placement) {
    using namespace hero::kernels::cpu;
    const auto& lay = expert_layout();
    const int64_t n = n_tok * k;
    auto& [hits, misses, bytes, available, split] = placement;
    if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        using fulcrum::Residency;
        fulcrum::RoutingPlan routes;
        const int tail_rank = d.peer == nullptr && d.remote_count == 0 ? tail_skip_rank() : 0;
        const auto* slots = d.host_res + size_t(d.layers) * size_t(d.n_expert);
        auto* lfu = d.timeline ? d.timeline->lfu.get() : nullptr;
        if (lfu && n_tok != 1) return fail_plan(d, "LFU requires single-token decode");
        const auto slot_of = [&](int32_t e) { return lfu ? lfu->slot(int(d.layers), e) : slots[e]; };
        const auto address = [&](int slot) {
            return (unsigned long long) (d.cache_base + (d.cache_slot_off ? size_t(d.cache_slot_off[slot])
                                                                           : size_t(slot) * size_t(d.cache_blob)));
        };
        const auto lookup = [&](int32_t e) {
            if (e < 0 || e >= d.n_expert) return Residency::Invalid;
            if (slot_of(e) >= 0) return Residency::Device;
            if (d.peer != nullptr && d.peer->has(d.layers, e)) return Residency::Peer;
            for (int r = 0; r < d.remote_count; ++r)
                if (d.remote[r]->holds(d.layers, e)) return Residency::Remote;
            return Residency::Host;
        };
        if (!routes.build({ids, size_t(n)}, int(k), tail_rank, lookup)) {
            d.failed = true;
            d.fail_layer = d.layers;
            d.fail = "invalid expert routing window";
            return;
        }
        d.tail_experts += routes.skipped();
        const int nmiss = routes.misses();
        GpuPlanSink& P = *d.plan;
        const uint64_t bb = bytes = lay.blob_bytes(d.layers);
        int m;
        if (d.timeline) {
            hits = routes.hits();
            misses = nmiss;
            if (size_t(hits + misses) != routes.groups().size())
                return fail_plan(d, "Fulcrum encountered an invalid or skipped expert");
            const int64_t capacity = std::min<int64_t>({P.staging_cap, d.timeline->slots, 64});
            available = bb * capacity;
            try {
                if (lfu) {
                    const auto placed = lfu->plan(int(d.layers), {ids, size_t(n)}, bb, d.timeline->profile, int(capacity));
                    if (placed.hits != hits || placed.misses != misses) return fail_plan(d, "inconsistent LFU routing");
                    available = placed.available_bytes;
                    split = placed.split;
                } else split = fulcrum::timeline_split(d.timeline->profile, hits, misses, bb, available);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Fulcrum placement: %s\n", e.what());
                return fail_plan(d, "Fulcrum cannot evaluate the profile for this layer");
            }
            m = split.transfers;
        } else {
            const bool pcie_ok = (d.pcie_num > 0 || d.pcie_model.on) && d.src->pcie_layer(d.layers);
            static const bool pcie_min1 = [] { const char* v = std::getenv("HERO_PCIE_MIN1"); return v && std::atoi(v) != 0; }();
            m = d.pcie_model.transfers(nmiss, routes.hits(), d.pcie_num, pcie_ok, pcie_min1);
        }
        int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
        ExpertPool::Copy copies[64 * 3];
        int copy_count = 0;
        const uint8_t* dma_src[64];
        int pcie_i0[64];
        const auto add_entry = [&](int i) {
            P.dst[entries] = i;
            P.tok[entries] = int32_t(i / k);
            ++entries;
        };
        for (const auto& group : routes.groups()) {
            const int32_t e = group.expert;
            int kd = -1;
            unsigned long long ptr = 0;
            if (group.residency == Residency::Skipped) {
                kd = -2;
            } else if (group.residency == Residency::Device) {
                kd = 0;
                ptr = address(slot_of(e));
            } else if (group.residency == Residency::Peer) {
                kd = 2;
            } else if (group.residency == Residency::Host) {
                if (d.fs != nullptr && d.fs->take(d.layers, e, ptr)) {
                    kd = 0;
                } else {
                    if (d.fs != nullptr) d.fs->note_miss(d.src, d.layers, e);
                    if ((lfu ? slot_of(e) >= 0 : miss_rank >= nmiss - m) && fetches < P.staging_cap && fetches < 64) {
                        const uint8_t* src = d.src->pinned(d.layers, e) ? d.src->blob(d.layers, e) : nullptr;
                        if (!src && d.timeline && d.timeline->bounce) {
                            uint8_t* host = d.timeline->bounce + size_t(fetches) * bb;
                            BlobPart parts[3];
                            const int count = d.timeline->parallel ? d.src->blob_parts(d.layers, e, parts) : 0;
                            if (count > 0) {
                                uint64_t offset = 0;
                                for (int r = 0; r < count; ++r) {
                                    const auto& part = parts[r];
                                    if (!part.p || part.at != offset || part.n > bb - offset)
                                        return fail_plan(d, "invalid mapped expert span");
                                    copies[copy_count++] = {host + offset, part.p, size_t(part.n)};
                                    offset += part.n;
                                }
                                if (offset != bb) return fail_plan(d, "incomplete mapped expert");
                                src = host;
                            } else if (d.src->copy_blob(d.layers, e, host)) src = host;
                        }
                        if (src != nullptr) {
                            kd = 1;
                            dma_src[fetches] = src;
                            pcie_i0[fetches] = group.first;
                            ++fetches;
                        }
                    }
                    ++miss_rank;
                }
            }
            routes.for_each_entry(group.first, [&](int i) { kind[i] = kd; });
            if (kd != 0) continue;
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            routes.for_each_entry(group.first, add_entry);
            ++groups;
        }
        if (d.timeline && (groups != hits || fetches != m))
            return fail_plan(d, "Fulcrum could not stage all scheduled GPU experts");
        P.start[groups] = entries;
        for (int q = 0; q < fetches; ++q) {
            const int i0 = pcie_i0[q];
            if (lfu && slot_of(ids[i0]) < 0) return fail_plan(d, "missing LFU upload destination");
            P.ptr2[q] = lfu ? address(slot_of(ids[i0]))
                                 : P.pcie_mode != 0 ? (unsigned long long) d.src->device_alias(d.layers, ids[i0])
                                 : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            routes.for_each_entry(i0, add_entry);
            ++d.pcie_experts;
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_pool(d, "publish", fetches);
        if (P.publish) P.publish(P.ctx);
        if (copy_count) d.pool->stage(copies, copy_count);
        trace_pool(d, "fetch", fetches);
        if (P.fetch) P.fetch(P.ctx, dma_src, P.pcie_mode != 0 ? 0 : fetches, (size_t) bb);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
}

}

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out, hero::kernels::cpu::NativeArithmetic arithmetic) {
    using namespace hero::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > MAXT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    if (k < 1 || k > kMaxWindowEntries / n_tok) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if (d.timeline && (!d.plan || !d.host_res || !d.cache_base || d.plan->cap < n_tok * k ||
                       d.plan->pcie_mode != 0 || !d.plan->publish || !d.plan->fetch || !d.plan->staging ||
                       d.plan->staging_cap < 0 || d.peer || d.remote_count || d.fs || tail_skip_rank() ||
                       d.pcie_model.on || d.pcie_num != 0))
        return fail_plan(d, "Fulcrum requires an unmodified single-device DMA routing plan");
    if (d.lookahead != nullptr) {
        if (d.lookahead->stats_on()) {
            if (d.layers == 0) d.lookahead->stats_window_start();
            d.lookahead->stats_score(d.layers, ids, n_tok * k, d.host_res, d.pcie_num);
        }
        d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) MAXT);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    if (native && d.nact_multi.size() < (size_t) MAXT * kNativeActBytes) d.nact_multi.resize((size_t) MAXT * kNativeActBytes);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (MAXT * k));
    const auto c0 = std::chrono::steady_clock::now();
    const FileExpertSource::DecodeScope decode_scope;

    static const int cold_env = [] {
        const char* v = std::getenv("HERO_COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : std::clamp(std::atoi(v), 0, 4);
    }();
    d.cold_mode = cold_env >= 0 ? cold_env : (d.src != nullptr && d.src->linux_file_defaults() ? 4 : 0);
    trace_pool(d, "begin");
    d.src->begin_layer(d.layers, ids, n_tok * k);
    trace_pool(d, "begun");
    if (!d.usage.empty())
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;

    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];
    fulcrum::Placement placement{};
    plan_routes(d, ids, n_tok, k, kind, placement);
    if (d.failed) return;
    if (d.peer != nullptr) {
        std::string perr;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            std::fprintf(stderr, "hero: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            for (int64_t i = 0; i < n; ++i) if (d.remote[r]->owns(i)) kind[i] = 2;
        }
    }
    static const bool dec_batch = [] { const char* v = std::getenv("HERO_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();

    static const bool device_plan = [] { const char* v = std::getenv("HERO_VERIFY_DEVICE_PLAN"); return v != nullptr && std::atoi(v) != 0; }();
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap && dec_batch && !device_plan);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] == -1) { any_cpu = true; break; }
    if (d.dres_check != nullptr && any_cpu) {
        bool published = false;
        for (int64_t i = 0; i < n && !published; ++i)
            published = ids[i] < 0 || ids[i] >= d.n_expert ||
                        d.dres_check[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] < 0;
        if (!published) ++d.stale_x;
    }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {

        const bool ep = d.remote_count > 0 && d.remote[0]->optimized_decode();
        for (int64_t t = 0; t < n_tok; ++t) {
            if (ep && std::all_of(kind + t * k, kind + (t + 1) * k, [](int32_t v) { return v >= 0; })) continue;
            if (native && hero::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, d.nact_multi.data() + (size_t) t * kNativeActBytes);
            else
                act_quant_q8_1(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();

    static thread_local std::vector<int64_t> miss;
    static thread_local std::vector<uint8_t> mstate;
    miss.clear();
    int64_t npend = 0;
    double cold_r_ms = 0;
    if (any_cpu) {
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (kind[i] == -1 && ids[i] >= 0 && ids[i] < d.n_expert &&
                std::find(miss.begin(), miss.end(), (int64_t) ids[i]) == miss.end())
                miss.push_back(ids[i]);
        if (d.cold_mode == 0) {
            d.src->prefetch(d.layers, miss.data(), (int64_t) miss.size());
        } else {
            mstate.assign(miss.size(), 0);
            const auto r0 = std::chrono::steady_clock::now();
            npend = d.src->prefetch_begin(d.layers, miss.data(), (int64_t) miss.size(), mstate.data());
            if (npend > 0 && d.cold_mode == 2) {
                d.src->prefetch_end();
                for (uint8_t& s : mstate) if (s == 1) s = 2;
                cold_r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
                d.ms_cold_wait += cold_r_ms;
            }
        }
    }

    auto take = [&](int64_t e, uint8_t want) {
        if (npend == 0) return true;
        for (size_t q = 0; q < miss.size(); ++q)
            if (miss[q] == e) return mstate[q] == want;
        return want == 0;
    };
    int njobs = 0, njobs_all = 0;
    bool first_pass = true;
    uint8_t want = 0;
    double run_ms_extra = 0, cr_ms = 0;
    for (;;) {
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (!first_pass && (e < 0 || e >= d.n_expert || kind[i] != -1 || !take(e, want)))
                continue;
            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            if (kind[i] == -2) {
                std::memset(row, 0, (size_t) H * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (kind[i] >= 0) {
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;

                if (!((kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(d.layers, e, zp);
                const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                nj.fmt = nullptr;
                if (zc) {
                    if (d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());
                    hero::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
                    f = lay.fmt[(size_t) d.layers];
                    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);
                    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);
                    nj.fmt = &f;
                    ++d.cold_zc;
                }
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi.data() + (size_t) t * kNativeActBytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    if (npend == 0) break;

    {
        const auto b0 = std::chrono::steady_clock::now();
        if (njobs > 0) {
            if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
            else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
            ++d.cold_batches;
        }
        const auto b1 = std::chrono::steady_clock::now();
        const double bm = std::chrono::duration<double, std::milli>(b1 - b0).count();
        run_ms_extra += bm;
        if (first_pass) { d.ms_cold_cr += bm; cr_ms = bm; }
        else d.ms_cold_cc += bm;
        if (first_pass) d.cold_ready += njobs;

        for (int jx = 0; jx < njobs; ++jx) d.jobs_multi[(size_t) jx].nt = 0;
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.job_of[(size_t) ids[i]] = -1;
        if (!first_pass) for (uint8_t& s : mstate) if (s == 2) s = 3;
        njobs_all += njobs;
        njobs = 0;
        first_pass = false;
        want = 2;
        bool left = false;
        for (uint8_t s : mstate) left = left || s == 1 || s == 2;
        if (!left) break;
        if (std::none_of(mstate.begin(), mstate.end(), [](uint8_t s) { return s == 2; })) {
            const auto w0 = std::chrono::steady_clock::now();
            (void) d.src->wait_landed(d.layers, miss.data(), (int64_t) miss.size(), mstate.data());
            d.ms_cold_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        }
    }
    }
    if (npend > 0) {
        d.src->prefetch_end();
        const FileExpertSource* fs = dynamic_cast<const FileExpertSource*>(d.src);
        const double r_ms = d.cold_mode == 2 ? cold_r_ms : (fs != nullptr ? fs->async_fill_us() / 1e3 : 0.0);
        ++d.cold_layers;
        d.cold_pending += npend;
        d.ms_cold_r += r_ms;
        d.ms_cold_hide += std::min(r_ms, cr_ms);
        njobs = njobs_all;
        d.ms_run += run_ms_extra;
        d.ms_jobs -= run_ms_extra;
    }
    const auto c3 = std::chrono::steady_clock::now();
    if (d.plan != nullptr) d.plan->cpu_jobs = njobs;
    trace_pool(d, "run", njobs);
    if (njobs > 0 && npend == 0) {
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->finish(out, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }
    if (d.peer != nullptr) {
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            std::fprintf(stderr, "hero: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    trace_pool(d, "ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    if (d.timeline) {
        const auto& [hits, misses, bytes, available, split] = placement;
        if (njobs != misses - split.transfers)
            return fail_plan(d, "Fulcrum CPU job count differs from the scheduled split");
        if (!d.timeline->record(d.layers, hits, misses, bytes, available, split,
                                njobs, d.plan->counts[0], d.plan->counts[2], n_tok,
                                1000.0 * (run_ms_extra + ms(c3, c4)), 1000.0 * ms(c0, c1)))
            return fail_plan(d, "cannot write FULCRUM_TRACE");
    }
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

#if HERO_EXPERT_NIBBLE_BUILT
        if (hero::core::nibble::layer(d.layers).on)
            hero::core::nibble::fatal(d.layers, "the expert source's hit split (expert_hit_run)",
                                        "it computes resident experts as GGUF blocks and fills slots with GGUF blobs");
#endif

        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }

                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) hero::kernels::cpu::expert_layout().blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                d.src->note_async_read(b, cs);
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);

        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }

        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        hero::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, hero::kernels::cpu::H,
                                              cs);
        if (d.hit_cpu_order)
            hero::kernels::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        else
            hero::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) cudaEventRecord((cudaEvent_t) d.hit_done, cs);

        if (d.hit_poke && d.hit_done != nullptr) (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        return;
    }

    if (!d.hit_pending) return;
    d.hit_pending = false;

    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    hero::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

}
