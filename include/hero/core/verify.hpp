#pragma once

#include <cstdio>

#include "hero/core/expert_source.hpp"
#include "hero/core/window_progress.hpp"
#include "hero/core/layer.hpp"
#include "hero/core/session.hpp"
#include "hero/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <cstdint>
#include <string>
#include <vector>

namespace hero::core {

struct AdaptGate {
    struct Tick { AdaptGate* gate; int32_t layer; };
    std::atomic<int32_t> landed{-1};
    std::atomic<bool> active{false};
    std::vector<uint8_t> has;
    std::vector<Tick> ticks;
    const int32_t* dvals = nullptr;
    volatile int32_t* hland = nullptr;
    int32_t reached() const {
        const int32_t a = landed.load(std::memory_order_acquire);
        if (hland == nullptr) return a;
        const int32_t b = *hland;
        return a > b ? a : b;
    }
};

class NativeHead;
class RemoteExpertOpt;

using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;
    const int32_t* h_res = nullptr;
    const uint8_t* cache_base = nullptr;
    const uint64_t* slot_off = nullptr;
    int64_t n_slots = 0;
    int64_t blob = 0;
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; }

    void diag(std::FILE* f) const;

    void trace_dump(std::FILE* f) const;

    bool release_gpu_waits(int timeout_ms);

    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);

    bool copy_logits(int t, float* host) const;
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }

    int nonfinite_row() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_row() : nf_row_; }
    int64_t nonfinite_pos() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_pos() : nf_pos_; }

    bool nonfinite_in(int t) const {
        if (next_ != nullptr && !last_stage()) return next_->nonfinite_in(t);
        return t >= 0 && t < 32 && ((nf_mask_ >> t) & 1u) != 0;
    }
    static bool nan_guard_on();

    int max_t() const { return max_t_; }

    void set_sampling(const hero::kernels::SamplerParams& sp) {
        sampling_ = sp;
        sampling_.logit_bias = logit_bias_host_.empty() ? nullptr : logit_bias_device_;
        if (next_) next_->set_sampling(sp);
    }

    bool set_logit_bias(const std::vector<float>& bias, std::string& err);

    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }

    void set_spec_q(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        spec_measure_ = false;
        if (next_) next_->set_spec_q(q, n_q);
    }

    void set_spec_proposal(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        spec_measure_ = true;
        if (next_) next_->set_spec_proposal(q, n_q);
    }

    int64_t spec_windows = 0;

    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }

    void set_handoff_rows(int rows) { handoff_rows_ = rows; }

    bool ar_live() { refresh_ar(); return ar_on(); }

    void set_handoff_flags(uint32_t* in_host, uint32_t* in_dev, uint32_t* out_host, uint32_t* out_dev) {
        hflag_in_h_ = in_host; hflag_in_d_ = in_dev; hflag_out_h_ = out_host; hflag_out_d_ = out_dev;
    }

    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }

    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    bool commit(int n_keep, std::string& err);

    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) slots_.size(); }

    bool run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err);

    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                       int32_t* out, std::string& err);

    bool commit_slots(std::string& err);

    bool commit_slot_prefixes(const int* keep, std::string& err);

    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }

    bool batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err);

    int batch_poll(PoolMultiFn pool, void* user, std::string& err);
    bool batch_busy() const { return b_running_.load(std::memory_order_acquire); }

    bool init_deferred_commit(int rows, std::string& err);
    bool deferred_commit_on() const { return dc_rows_ > 0; }

    bool batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err);

    bool batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                           const int64_t* pos, std::string& err);

    int batch_serve(PoolMultiFn pool, void* user);
    void set_external_serve(bool on) { ext_serve_.store(on, std::memory_order_release); }

    void set_slot_sampling(int slot, const hero::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) slot_sp_[(size_t) slot] = sp;
        if (next_) next_->set_slot_sampling(slot, sp);
    }
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }

    static void set_commit_async(bool on);

    bool wait_commit(std::string& err);

    void set_stream(cudaStream_t s) { ext_stream_ = s; }

    void set_always_publish(bool on) {
        always_publish_ = on;
        if (on) device_plan_ = false;
    }

    bool set_adapt_gate(AdaptGate* g) {
        if (g != nullptr && device_plan_) return false;
        adapt_gate_ = g;
        return true;
    }
    double ms_gate = 0;
    cudaStream_t stream() const { return cs_; }
    int device() const { return device_; }

    bool capture_all(std::string& err);
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);

    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);

    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return window_.active(); }

    bool done(std::string& err);

    bool pl_finish(int32_t* out, std::string& err);

    bool pl_commit_async(int n_keep, std::string& err);

    void absorb_stats(Verifier& o);

    void diag_pipelined(std::FILE* f, const char* name) const;

    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }

    void set_taps(const std::vector<int>& layers) { tap_req_ = layers; }
    const float* tap_dev() const { return tap_dev_; }
    bool tapping() const { return tap_on_; }

    GpuPlanSink* plan_sink() { return &sink_; }

    void set_split(bool on) { split_ = on; }

    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }

    void set_pre_launch(std::function<bool(cudaStream_t cs, std::string& err)> f) { pre_launch_ = std::move(f); }

    void set_pcie_balance(PcieModel* model) { bal_ = model; }
    void pause_pcie_balance(bool paused) {
        bal_paused_ = paused;
        if (bal_ != nullptr && m_bal_ != nullptr) bal_->on = !paused;
    }
    bool pcie_balance_on() const { return bal_ != nullptr && m_bal_ != nullptr; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;

    std::string profile_report();

    std::string profile_by_t_report();

    std::string route_stats_report();

private:
    RemoteExpertOpt* remote_opt_ = nullptr;
    bool capture(int T, std::string& err);

    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;
    int row_base_ = 0;
    int brow_[8] = {};
    bool last_batch_ = false;
    std::map<std::vector<int>, cudaGraphExec_t> exec_bm_, commit_bm_;
    std::map<std::vector<int>, uint64_t> bm_used_;
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;
    int last_rows_[8] = {};
    std::vector<int> bkey(const int* rows, int S, int hbase) const {
        std::vector<int> k = batch_key(rows, S, hbase);
        k.push_back(ar_off_ ? 1 : 0);
        return k;
    }
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        std::vector<int> k;
        k.reserve((size_t) S + 1);
        k.push_back(hbase);
        for (int t = 0; t < S; ++t) k.push_back(rows[t]);
        return k;
    }

    std::atomic<bool> b_running_{false};
    std::atomic<int64_t> b_k_{0};
    std::atomic<bool> ext_serve_{false};

    std::atomic<int64_t> b_last_{0};
    void ring_now() {
        b_last_.store((int64_t) std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    std::chrono::steady_clock::time_point last_ring() const {
        return std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(b_last_.load(std::memory_order_acquire)));
    }
    std::chrono::steady_clock::time_point ext_checked_{};
    int32_t b_out_[8] = {};
    std::vector<hero::kernels::SamplerParams> slot_sp_;
    bool sample_rows(int S, std::string& err);
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[8] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);

    int dc_rows_ = 0;
    bool staging_deferred_ = false;
    float *dc_qkv_ = nullptr, *dc_h_ = nullptr, *dc_gate_ = nullptr, *dc_beta_ = nullptr, *dc_idx_ = nullptr;
    float* dc_hist_ = nullptr;
    void* dc_arena_ = nullptr;
    int32_t *h_commitd_ = nullptr, *m_commitd_ = nullptr, *commitd_ = nullptr;
    std::map<std::vector<int>, cudaGraphExec_t> save_bm_, dcommit_bm_;
    bool capture_deferred(const int* rows, int S, int hbase, std::string& err);

    bool evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err);

    bool instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key, const char* what,
                              std::string& err, int keep_t = -1, unsigned long long flags = 0);

    bool evict_window_graph(int keep_t, bool& evicted, std::string& err);
    bool no_window_eviction_ = false;

#if !defined(HERO_USE_HIP) && !defined(HERO_HIP_GFX906) && !defined(HERO_GPU_METAL)
    std::vector<cudaGraphNode_t> prio_forks_;
    std::vector<std::pair<cudaGraphNode_t, int>> prio_tails_;
#endif
    void note_prio_fork(cudaStream_t from);
    void note_prio_tail(cudaStream_t on, int prio);
    void apply_node_priorities(cudaGraph_t graph, int T);
    void collect_profile();
    void accumulate_profile(const unsigned long long* stamps);
    void accumulate_profile_inner(const unsigned long long* stamps);

    cudaStream_t ext_stream_ = nullptr;
    bool always_publish_ = false;
    bool adapt_gate_wait(int32_t layer, std::string& err);
    AdaptGate* adapt_gate_ = nullptr;
    void pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]);
    cudaEvent_t ev_done_ = nullptr, ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;
    WindowProgress window_;
    bool fl_prof_ = false, fl_ple_ = false, commit_live_ = false;
    static bool mapped(size_t bytes, void** h, void** d);
    void advance_ple(int n_keep);
    void publish_empty_if_needed(uint32_t want);
    int poll_batch_layer(int64_t k, bool external, std::string& err);
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    std::vector<uint32_t> pl_ple_rows_;
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
    hero::kernels::SamplerParams sampling_ = [] {
        hero::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    const int32_t* hist_d_ = nullptr;
    const int32_t* spec_q_ = nullptr;
    int spec_nq_ = 0;
    bool spec_measure_ = false;
    int32_t* d_spec_ = nullptr;
    int hist_len_ = 0;
    bool head_sampling_ = true;
#if defined(HERO_GPU_METAL)
    void* metal_ = nullptr;
#endif
    std::vector<float> logit_bias_host_;
    float* logit_bias_device_ = nullptr;
    int device_ = -1;
    unsigned long long* rr_stats_ = nullptr;
    std::atomic<bool> released_{false};
    bool all_resident_ = false;

    bool ar_off_ = false;
    bool ar_on() const { return all_resident_ && !ar_off_; }
    void refresh_ar();
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;
    const int32_t* h_res_ = nullptr;
    bool device_plan_ = false;
    uint32_t* skip_ = nullptr;
    unsigned* qcnt_ = nullptr;
    unsigned long long* slot_off_d_ = nullptr;
    int64_t lb_ = 0, le_ = -1;
    int handoff_rows_ = 0;
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    uint32_t* hflag_in_h_ = nullptr;
    uint32_t* hflag_in_d_ = nullptr;
    uint32_t* hflag_out_h_ = nullptr;
    uint32_t* hflag_out_d_ = nullptr;
    uint32_t* hcount_d_ = nullptr;
    uint32_t* herr_h_ = nullptr;
    uint32_t* herr_d_ = nullptr;
    uint32_t* hdrop_h_ = nullptr;
    uint32_t* hdrop_d_ = nullptr;
    bool handoff_failed(std::string& err) const;
    int prelaunched_ = 0;

    bool prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool chain_overlap() const;
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool copy_used_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);

    void trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const;
    unsigned long long* trace_h_ = nullptr;
    unsigned long long* trace_m_ = nullptr;
    size_t trace_n_ = 0;
    static constexpr int kProfPer = 33;

    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};
    int64_t prof_windows_ = 0;
    double prof_t_sum_[9][2][kProfPer] = {};
    int64_t prof_t_win_[9] = {};
    bool rs_on_ = false;
    unsigned long long* rs_dev_ = nullptr;
    int64_t rs_win_[9] = {};

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    float* ple_key_ = nullptr;
    float* ple_val_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;

    bool df_branch_ = false;
    cudaStream_t df_side_[2] = {};
    cudaEvent_t df_fork_ = nullptr;
    cudaEvent_t df_join_[2] = {};

    cudaGraphExec_t exec_[2][9] = {};
    cudaGraphExec_t exec_nr_[2][9] = {};
    bool launched_[2][9] = {}, launched_nr_[2][9] = {};
    int sel_long_ = 0;

    cudaStream_t side_ = nullptr;
    cudaEvent_t mfork_ = nullptr, mjoin_ = nullptr;

    cudaStream_t side2_ = nullptr;
    cudaEvent_t pfork_ = nullptr, pjoin_ = nullptr;
    cudaGraphExec_t commit_exec_ = nullptr;

    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr;
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;

    bool tap_on_ = false;
    std::vector<int> tap_req_;
    std::vector<int> tap_layers_;
    std::vector<int> tap_slot_;
    float* tap_dev_ = nullptr;
    float* tap_scratch_ = nullptr;
    float* h_tap_ = nullptr;     float* m_tap_ = nullptr;
    std::FILE* tap_file_ = nullptr;
    void tap_write(int T, const int32_t* tokens, int64_t pos0);
    uint32_t* h_nf_ = nullptr;   uint32_t* m_nf_ = nullptr;
    int nf_row_ = -1;
    int64_t nf_pos_ = -1;
    uint32_t nf_mask_ = 0;
    void note_nonfinite(int T, const int64_t* pos_b);
    float* h_x_ = nullptr;       float* m_x_ = nullptr;
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;
    float* h_w_ = nullptr;       float* m_w_ = nullptr;
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;

    unsigned long long* h_bal_ = nullptr; unsigned long long* m_bal_ = nullptr;
    std::vector<double> bal_p_;
    std::vector<int32_t> bal_nc_, bal_np_, bal_nv_;
    std::vector<char> bal_ok_;
    PcieModel* bal_ = nullptr;
    bool bal_paused_ = false;
    void pcie_balance_window(int64_t steps, int G);
    cudaEvent_t commit_done_ = nullptr;
    bool commit_pending_ = false;
    cudaStream_t copy_ = nullptr;
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;
    int64_t plan_i32_ = 0;
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;
    std::function<bool(cudaStream_t, std::string&)> pre_launch_;
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;

    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    uint8_t* xil_ = nullptr;
    uint8_t* sh_xq_ = nullptr;
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;
    int32_t* sel_ = nullptr;
    int32_t* topk_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;
    uint8_t* staging_ = nullptr;
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;
    float* nat_xr_ = nullptr;

    const float* had_sx_ = nullptr;
    const float* had_sh_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;
    int32_t* one_ = nullptr;
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}
