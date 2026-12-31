#include "hero/core/conversation_file.hpp"
#include "hero/kernels/cvec.hpp"
#include "startup.hpp"
#include "nibble_cache.hpp"
#include "hero/core/layer.hpp"
#include "hero/core/layout.hpp"
#include "hero/core/session.hpp"
#include "hero/artifact/gguf_reader.hpp"
#include "hero/kernels/cpu/expert.hpp"
#include "hero/kernels/cpu/hadamard.hpp"
#include "hero/kernels/iq_kernels.hpp"
#include "hero/prefill/prefill.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#if defined(HERO_PREFILL_MMQ)
#include "hero/prefill/moe_mmq.hpp"
#endif
#if defined(HERO_GPU_METAL)
namespace hero::metal_engine { void set_model_shard(const char* shard1); }
#endif

namespace hero::program {

static int configure_prompt(Options& o) {
    if (o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.empty())) {
        o.prefill_auto = false;
        o.prefill_chunk = 2048;
    }
    if (o.tokens.empty() && o.serve) {
        o.tokens = {248045};
        o.max_new = 1;
        o.stop_eos = true;
    }
    if (o.tokens.empty()) {
        std::fprintf(stderr, "hero generate: supply --tokens or --tokens-file with token IDs from the model tokenizer\n");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        std::fprintf(stderr, "hero generate: invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us\n");
        return 2;
    }
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        std::fprintf(stderr, "hero generate: --kv must be fp16, int8, q4_0 or k8v4\n");
        return 2;
    }
    hero::core::qsa_set_kv_int8(o.kv == "int8");
    hero::core::qsa_set_kv_q4(o.kv == "q4_0");

    const char* kv_rot = std::getenv("HERO_KV_ROT");
    hero::core::qsa_set_kv_int8_rotate(kv_rot != nullptr && kv_rot[0] == '1');
    if (kv_rot != nullptr && kv_rot[0] == '1' && o.kv == "int8")
        std::fprintf(stderr, "hero generate: HERO_KV_ROT=1: INT8 K/V through the Hadamard rotation (opt-in)\n");
    hero::core::qsa_set_kv_hybrid(o.kv == "k8v4");
    if (o.kv_resident < 0) {
        std::fprintf(stderr, "hero generate: --kv-resident must be >= 0\n");
        return 2;
    }
    hero::core::qsa_set_kv_resident(o.kv_resident);

    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);
    }

    if (o.lookup_chain > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        const int chain_base = o.spec;
        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));
    }

    if (!o.adapt_every_given && o.spec >= 2 && o.adapt_every > 0) {
        const char* e = std::getenv("HERO_SPEC_ADAPT_EVERY");
        const char* w = std::getenv("HERO_SPEC_ADAPT_WARM");
        const int n = e ? std::atoi(e) : 0;
        const long long wr = w ? std::atoll(w) : 0;
        if (n > 0 && n < o.adapt_every && wr > 0) { o.adapt_warm_every = n; o.adapt_warm_rounds = wr; }
    }
    hero::core::layer_set_shared_early(!o.shared_late);
    return 0;
}

static int configure_weights(Options& o, bool scheduled) {
    if (!o.native_preset.empty()) {
        try {

            o.native_shards = hero::gguf_split_paths(o.native_preset);

            if (o.ple_gguf.empty() && !o.no_ple) {
                const hero::GgufModel model(o.native_shards);
                size_t at = 0;
                if (model.find("per_layer_token_embd.weight", &at) != nullptr) o.ple_gguf = o.native_shards[at];
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hero generate: --native %s: %s\n", o.native_preset.c_str(), e.what());
            return 2;
        }
        if (o.no_ple || o.ple_gguf.empty()) {
            std::fprintf(stderr, "hero generate: --native requires --ple-gguf (the PLE key is native too), and no "
                                 "shard of the model holds per_layer_token_embd.weight\n");
            return 2;
        }
        o.stream_token = true;
        o.gr_native_mmvf = true;
        o.native_bf16 = o.native_bf16_extra = true;
        o.native_ple_key = o.native_moe_combine = o.native_gdn = o.native_router = true;
        o.native_qsa = o.native_qsa_indexer = o.native_rope = o.native_ple_postops = true;
        if (o.native_head_gguf.empty()) o.native_head_gguf = o.native_preset;
        if (o.native_dense_gguf.empty()) {

            o.native_dense_gguf = o.native_shards;

            bool ple_only = false;
            try {
                hero::GgufFile pg(o.ple_gguf);
                if (const hero::MetaValue* v = pg.get("general.architecture")) ple_only = v->s == "hero-ple";
            } catch (const std::exception&) {}
            if (!ple_only &&
                std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.ple_gguf) == o.native_dense_gguf.end())
                o.native_dense_gguf.push_back(o.ple_gguf);
        }

    }
    if (o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.empty())) {
        std::fprintf(stderr, "hero generate: --logits-stride > 1 requires --max-new 1 and --dump-logits\n");
        return 2;
    }
    if (o.no_ple && !o.ple_gguf.empty()) {
        std::fprintf(stderr, "hero generate: --no-ple and --ple-gguf are mutually exclusive\n");
        return 2;
    }
    if (o.native_ple_postops && o.no_ple) {
        std::fprintf(stderr, "hero generate: --native-ple-postops requires PLE enabled\n");
        return 2;
    }
    if (!o.no_ple && o.ple_gguf.empty()) {
        std::fprintf(stderr, "hero generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation\n");
        return 2;
    }

    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "hero generate: --max-context must be below 2^31\n");
        return 2;
    }
    if (scheduled && o.prefill_until > 0 && o.prefill_until < int64_t(o.tokens.size()) - 1) {
        std::fprintf(stderr, "hero: FULCRUM_PROFILE requires prefill through the penultimate prompt token\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "hero generate: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    return 0;
}

static int configure_rope(const Options& o, hero::kernels::RopeScaling& rope_cfg) {
    {
        using RST = hero::kernels::RopeScalingType;

        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "hero generate: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }

        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "hero generate: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }

        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "hero generate: --rope-scale %g must be >= 1 (it extends the context, not shrinks it)\n",
                         o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "hero generate: --rope-freq-base must be a base above 1 (0 = the model's)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "hero generate: invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)\n");
            return 2;
        }
    }
    return 0;
}

static int validate_execution(Options& o, bool multi_gpu) {
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0 || std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                           [](int slots) { return slots < 0; }) ||
        (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0) ||
        (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)) {
        std::fprintf(stderr, "hero generate: invalid sampling or resource parameter\n");
        return 2;
    }
    if (o.expert_cache_remote_placement != "stripe" && o.expert_cache_remote_placement != "layer") {
        std::fprintf(stderr, "hero generate: --expert-cache-remote-placement must be stripe or layer\n");
        return 2;
    }
    if (o.remote_expert_opt && !o.serve) {
        std::fprintf(stderr, "hero generate: --remote-expert-opt requires --serve\n");
        return 2;
    }

    if (o.peer_device >= 1 && (!o.layer_split.empty() || o.expert_cache_remote[0] > 0)) {
        std::fprintf(stderr, "hero generate: --peer-device cannot be combined with %s\n",
                     !o.layer_split.empty() ? "--layer-split (use one or the other)"
                                            : "--expert-cache-device1..3 (the peer tier already caches experts there)");
        return 2;
    }

    if (o.native_flash_attn_short && o.max_context > 256) {
        std::fprintf(stderr, "hero generate: --native-flash-attn-short requires --max-context <=256\n");
        return 2;
    }
    if (o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages)) {
        std::fprintf(stderr, "hero generate: --native-flash-attn-short requires the normal decode loop for status validation\n");
        return 2;
    }

    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        std::fprintf(stderr, "hero generate: --gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them without --layer-split\n");
        return 2;
    }
    if (!o.native_head_gguf.empty()) {
        try {
            o.native_head_shards = o.native_head_gguf == o.native_preset ? o.native_shards
                                                                         : hero::gguf_split_paths(o.native_head_gguf);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hero generate: --native-head-gguf %s: %s\n", o.native_head_gguf.c_str(), e.what());
            return 2;
        }
    }
    if (o.native_ple_key && (o.native_dense_gguf.empty() || o.no_ple)) {
        std::fprintf(stderr, "hero generate: --native-ple-key requires PLE and --native-dense-gguf\n");
        return 2;
    }
    if (o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.empty())) {
        std::fprintf(stderr, "hero generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches\n");
        return 2;
    }
    return 0;
}

static int configure_cpu_kernels(Options& o) {
    hero::kernels::cpu::expert_set_oracle_q8_0(o.cpu_oracle_q8_0);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86) || defined(HERO_GPU_METAL)

    const char* isa_floor = hero::kernels::cpu::isa_floor_build();
#if defined(HERO_GPU_METAL)
    hero::metal_engine::set_model_shard(o.native_preset.c_str());
    o.mmap_experts = true;
    if (false) {
#else
    if (!hero::kernels::cpu::cpu_avx2_ok() && isa_floor[0] == '\0') {
#endif
        std::fprintf(stderr, "hero generate: this CPU (%s) does not support AVX2 with FMA and F16C, which this engine's "
                             "CPU expert kernels need; HERO runs on Intel Haswell (2013), AMD Zen (2017) or newer. "
                             "Older CPUs are EXPERIMENTAL and slow: setup compiles an engine for them on this PC "
                             "(HERO_ISA_FLOOR, see \"Older CPUs\" in docs/INSTALL.md)\n",
                     hero::kernels::cpu::cpu_name().c_str());
        return 2;
    }
    if (isa_floor[0] != '\0') {
        const bool avx_floor = std::strcmp(isa_floor, "avx") == 0;
        if (avx_floor ? !hero::kernels::cpu::cpu_avx1_ok() : !hero::kernels::cpu::cpu_sse42_ok()) {
            std::fprintf(stderr, "hero generate: this engine is the older-CPU build for %s, which this CPU (%s) does "
                                 "not have%s\n", avx_floor ? "AVX" : "SSE4.2 with POPCNT",
                         hero::kernels::cpu::cpu_name().c_str(),
                         avx_floor ? "; compile it with HERO_ISA_FLOOR=none" : "");
            return 2;
        }
        if (!hero::kernels::cpu::cpu_avx2_ok())
            std::fprintf(stderr, "hero generate: EXPERIMENTAL older-CPU build (ggml-cpu for %s): this CPU has no AVX2, "
                                 "so the CPU's experts run on ggml-cpu's kernels - expect it to be slow\n", isa_floor);
        else
            std::fprintf(stderr, "hero generate: this is the older-CPU build (ggml-cpu for %s); this CPU has AVX2, "
                                 "and the normal build is faster on it\n", isa_floor);
    }

#else
    if (o.cpu_oracle_q8_0) {
        std::fprintf(stderr, "hero generate: --cpu-oracle-q8-0 is the x86 Q8_0 activation contract; this CPU uses the "
                             "scalar quantizer\n");
        return 2;
    }
#endif
    return 0;
}

static int load_expert_layout(const Options& o, bool scheduled) {
    std::string err;
    if (!o.native_head_gguf.empty() && !o.stream_token) {
        std::fprintf(stderr, "--native-head-gguf requires --stream-token\n");
        return 2;
    }

    {
        const hero::core::ModelGeometry g0;
        if (!hero::kernels::cpu::expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err)) {
            std::fprintf(stderr, "hero generate: %s\n", err.c_str());
            return 1;
        }

        const auto& lay = hero::kernels::cpu::expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (!hero::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
                std::fprintf(stderr, "hero generate: layer %lld's experts are %s/%s (ggml types %d/%d), which this "
                                     "engine has no GPU kernels for\n", (long long) l,
                             hero::ggml_type_name((uint32_t) f.gu_type), hero::ggml_type_name((uint32_t) f.d_type),
                             f.gu_type, f.d_type);
                return 1;
            }
#if defined(HERO_PREFILL_MMQ)

            (void) hero::prefill::mmq::supported(f.gu_type);
            (void) hero::prefill::mmq::supported(f.d_type);
#endif
        }

        if (hero::kernels::cpu::hadamard_spec().any()) {
            std::fprintf(stderr, "hero generate: APR pack: Hadamard-folded experts (block %d)\n",
                         hero::kernels::cpu::hadamard_spec().block);
#if defined(HERO_USE_HIP) || defined(HERO_HIP_GFX906)
            int dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                std::string arch(p.gcnArchName);
                if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
                if (arch != "gfx1151")
                    std::fprintf(stderr, "hero generate: warning: Hadamard-folded experts are validated end to end "
                                         "on gfx1151 among AMD GPUs, not yet on %s\n", arch.c_str());
            } else {
                (void) cudaGetLastError();
            }
#endif
        }
    }
    const bool native_pack = hero::kernels::cpu::expert_layout().native;
    if (scheduled && !native_pack) {
        std::fprintf(stderr, "hero: FULCRUM_PROFILE requires a native expert pack\n");
        return 2;
    }
    return 0;
}

int configure_model(Options& o, hero::kernels::RopeScaling& rope, bool scheduled, bool distributed) {
    if (const int code = configure_prompt(o)) return code;
    if (const int code = configure_weights(o, scheduled)) return code;
    if (const int code = configure_rope(o, rope)) return code;
    if (const int code = validate_execution(o, distributed)) return code;
    if (const int code = configure_cpu_kernels(o)) return code;
    return load_expert_layout(o, scheduled);
}

void configure_nibbles(Options& o) {
    namespace nib = hero::core::nibble;
    const bool nib_asked = nib::config().on || nib::config().error.rfind("HERO_EXPERT_NIBBLE=", 0) == 0;
    if (nib_asked) {
        std::string why = nibble_refusal(o);
        if (why.empty()) {
            nib::set_layers(nib::plan_layers(hero::kernels::cpu::expert_layout(), why));
            if (why.empty() && !nib::any_on())
                why = "no layer of this pack is IQ2_S / IQ3_XXS / IQ3_S at 2560 x 640 among HERO_EXPERT_NIBBLE_FMTS "
                      "and outside HERO_EXPERT_NIBBLE_SKIP";
            if (why.empty()) (void) hero::prefill::Prefill::nibble_prompt_check(why);
        }
        if (!why.empty()) {

            std::fprintf(stderr, "hero generate: WARNING: HERO_EXPERT_NIBBLE is off for this start: %s; the expert slots "
                                 "stay GGUF blocks\n", why.c_str());
            nib::set_layers({});
        } else {
            o.adapt_swaps = 0;
            o.peer_adapt_swaps = 0;
            const auto& lay = hero::kernels::cpu::expert_layout();
            int64_t n_on = 0, by_fmt[3] = {0, 0, 0};
            uint64_t more = 0;
            for (int64_t l = 0; l < lay.n_layers; ++l) {
                const nib::LayerVram& v = nib::layer(l);
                if (!v.on) continue;
                ++n_on;
                ++by_fmt[v.gu_type == nib::kIQ2_S ? 0 : v.gu_type == nib::kIQ3_XXS ? 1 : 2];
                more += (v.slot_bytes - (v.raw_bytes + 255) / 256 * 256) * (uint64_t) lay.n_expert;
            }
            std::fprintf(stderr, "hero generate: HERO_EXPERT_NIBBLE: %lld of %lld layers keep their gate/up experts as 4-bit "
                                 "codes in VRAM (IQ2_S %lld, IQ3_XXS %lld, IQ3_S %lld), %.2f GiB more VRAM than their GGUF "
                                 "blobs for all %lld experts of each; the adaptive tier is off (--adapt-swaps 0)%s\n",
                         (long long) n_on, (long long) lay.n_layers, (long long) by_fmt[0], (long long) by_fmt[1],
                         (long long) by_fmt[2], (double) more / 1073741824.0, (long long) lay.n_expert,
                         nib::config().recheck ? "; HERO_EXPERT_NIBBLE_RECHECK: every slot's hash after each request" : "");
        }
    }
}

bool load_control_vectors(const Options& o, const hero::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            hero::GgufFile f(path);
            const hero::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const hero::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                std::fprintf(stderr, "hero generate: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const hero::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!hero::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err)) return false;
    {
        hero::core::SessionIdentityBuilder b(0x43564543ull);
        b.i64("mode", o.cvec_mode);
        b.i64("first", first);
        b.i64("last", last);
        b.i64("single", single);
        b.bytes("dir", dir.data(), dir.size() * sizeof(float));
        b.bytes("scale", s.data(), s.size() * sizeof(float));
        digest = b.digest();
        if (digest == 0) digest = 1;
    }
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");

    std::fprintf(stderr, "hero generate: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}
