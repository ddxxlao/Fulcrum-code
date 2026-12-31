#pragma once

#include "hero/core/coupled_draft.hpp"
#include "hero/kernels/cpu/pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace hero::program {

struct Options {
    std::string pack = "pack/full";
    std::vector<int64_t> tokens;
    int64_t max_new = 16;
    int64_t max_context = 4096;
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float temperature = 1.0f;
    std::string dump_logits;
    int64_t logits_stride = 1;

    std::string ple_gguf;
    bool no_ple = false;
    bool stream_token = false;
    bool check_logits = false;
    bool gr_fp32_activations = false;
    bool gr_native_mmvf = false;
    bool native_bf16 = false;
    bool native_bf16_extra = false;
    bool native_ple_key = false;
    bool native_moe_combine = false;
    bool native_gdn = false;
    bool native_flash_attn_short = false;
    bool native_qsa_indexer = false;
    bool native_qsa = false;

    std::string rope_scaling;
    double rope_scale = 0;
    double rope_freq_base = 0;
    double rope_freq_scale = 0;
    double yarn_orig_ctx = 0;
    double yarn_ext_factor = -1.0;
    double yarn_attn_factor = 1.0;
    double yarn_beta_fast = 32.0;
    double yarn_beta_slow = 1.0;
    bool native_rope = false;
    bool native_ple_postops = false;
    bool native_router = false;
    bool cpu_oracle_q8_0 = false;
    std::string native_head_gguf;
    std::vector<std::string> native_dense_gguf;

    std::vector<std::string> native_shards, native_head_shards;

    std::string native_preset;

    std::string embd_gguf;

    std::string ple_io = "direct";
    bool ple_io_explicit = false;
    int64_t ple_row_cache = 1 << 20;
    int ple_inflight = 256;
    double ple_delay_us = 0;
    bool ple_sync_submit = false;
    std::string kv = "fp16";
    int64_t kv_resident = 0;
    bool kv_grow = false;
    std::string dump_residual;

    std::string dump_mixed;

    std::string dump_layers;

    std::string dump_halves;

    std::string dump_routing;
    bool no_capture = false;
    bool no_pool = false;
    bool sync_every_layer = false;

    bool stage_timing = false;

    bool graph_only = false;
    bool gpu_only_full = false;
    int pool_workers = 0;
    int pool_tasks = 0;

    hero::kernels::cpu::PoolAffinity pool_affinity = hero::kernels::cpu::PoolAffinity::All;

    bool pool_measure = false;

    std::string host_core;

    std::string pool_cores;

    std::string aux_cpus;

    bool no_host_worker = false;
    bool coupled_draft = hero::core::coupled_draft_env();
    bool mmap_experts = false;
    std::string shared_expert_arena;
    bool resident_cpu_experts = false;

    bool resident_pin = false;
    uint64_t resident_headroom = 8ull << 30;
    bool resident_soft = false;
    bool resident_cpu_explicit = false;

    uint64_t resident_budget = 0;

    int expert_cache = 0;
    std::array<int, 3> expert_cache_remote{};
    std::array<bool, 3> expert_cache_remote_auto{};
    bool remote_expert_opt = false;
    std::string expert_cache_remote_placement = "stripe";
    bool expert_cache_cpu_order = false;

    bool expert_cache_per_layer = false;

    int peer_device = -1;
    int peer_reserve_mib = 600;
    int64_t peer_slots = 0;
    int peer_adapt_swaps = -1;

    int64_t peer_prefill_rows = -1;

    bool no_ple_prefetch = false;

    std::string expert_profile;

    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;

    bool no_hit_poke = false;

    bool gpu_stages = false;
    bool stats = false;
    bool shared_late = false;
    bool keep_canonical = false;
    bool no_token_graph = false;
    bool no_fused_gr = false;
    bool no_fast_attn = false;
    bool no_publish_kernel = false;
    bool no_fused_gdn = false;
    bool no_fast_select = false;

    int vram_reserve_mib = 700;
    bool vram_reserve_given = false;

    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;

    int vram_reserve_later_mib = -1;

    int64_t prefill_chunk = 0;

    bool prefill_auto = false;

    int64_t prefill_auto_max = 8192;

    int64_t prefill_auto_cap = 0;

    bool prefill_auto_bare = false;
    bool prefill_gfx12_16k = false;

    double prefill_pipe = -1.0;
    bool no_split_rows = false;

    bool no_prefill_borrow = false;

    int64_t prefill_until = 0;

    std::string dump_final_r;

#if defined(HERO_GPU_METAL)
    int spec = 2;
#else
    int spec = 0;
#endif

    int batch = 0;

    bool trim_stage_weights = false;

    int batch_groups = 1;
    bool batch_groups_set = false;
    bool batch_groups_auto = false;
    bool batch_mtp = false;
    std::string spec_oracle;
    int spec_corrupt = 0;

    std::string spec_follow;

    std::string window_hashes;

    std::string mtp;
    int64_t mtp_window = 32768;

    double pcie_frac = -1.0;
    bool pcie_frac_auto = false;
    double pcie_probe_gbps = 0.0;
    std::string pcie_mode = "auto";

    int adapt_every = 4;
    bool adapt_every_given = false;
    int adapt_warm_every = 0;
    int64_t adapt_warm_rounds = 0;
    int adapt_iv(int64_t rounds) const { return adapt_warm_every > 0 && rounds < adapt_warm_rounds ? adapt_warm_every : adapt_every; }
    float adapt_decay = 0.7f;

    float adapt_min_gain = 1.5f;

    int adapt_async = 0;
    int adapt_async_given = -1;
    bool adapt_async_self = false;

    double spec_min_p = 0.0;

    bool stop_eos = false;
    std::vector<int64_t> eos_ids = {248044, 248046};
    bool spec_split = false;

    std::string layer_split;

    std::string split_device;

    bool split_skip_if_fits = false;

    bool serve = false;

    bool vision = false;
    int adapt_swaps = 96;

    int prompt_cache = 6;
    int64_t conversation_cache_mib = -1;
    int conversation_cache_slots = 4;
    int64_t conversation_cache_min_free_mib = 2560;

    int64_t conversation_cache_min_tokens = 0;

    int64_t conversation_cache_park_gain = 0;

    int64_t memory_limit_mib = -1;

    int64_t session_min_free_mib = 4096;
    bool session_save_reclaim = false;

    int64_t prompt_cache_every = 16384;
    bool prompt_cache_tail = false;
    bool prompt_cache_spread = false;

    int64_t prompt_cache_root = 2048;

    int64_t turn_token = 248045;

    int64_t tail_role_token = -1;

    int64_t short_read = 64;
    bool prefill_head_alias = false;

    int pipeline_windows = -1;

    int suffix_draft = 3;

    int mtp_max_t = 0;

    int lookup_chain = 0;
    int lookup_chain_min = 3;

    bool mtp_hnorm_stream = false;

    std::string mtp_q4;

    std::string mtp_draft_vocab;

    std::string draft, draft_model;
    double draft_conf = 0.0;
    int draft_cap = 0;

    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;
    int cvec_mode = 1;
    int cvec_single = -1;
};

enum class ParseStatus { Run, Help, Error };

ParseStatus parse_options(int argc, const char* const* argv, Options& options);
bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err);
void usage();

}
