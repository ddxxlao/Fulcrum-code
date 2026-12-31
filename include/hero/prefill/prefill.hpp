#pragma once

#include "hero/core/expert_cache.hpp"
#include "hero/core/expert_source.hpp"
#include "hero/core/layer.hpp"
#include "hero/core/session.hpp"
#include "hero/core/weights.hpp"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>

namespace hero::core { class PeerExperts; }
namespace hero::kernels::cpu { class ExpertPool; }

namespace hero::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;
    int64_t experts_streamed = 0;
    int64_t experts_dma = 0;
    int64_t experts_resident = 0;
    int64_t experts_direct = 0;
    int64_t experts_cpu = 0;
    double cpu_share = 0;
    double ms_ple = 0;
};

}
namespace hero::core { class MtpDrafter; }
namespace hero::prefill {

void warm_gemm_libraries(int device);

class Prefill {
public:

    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err, const char** why = nullptr);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    void reset();

    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0,
              bool borrow_spill = false);

    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err);
    int64_t chunk() const;

    static void set_pinned_share(double share);
    static double pinned_share();

    static int64_t stream_all_min_tokens();

    static int64_t pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio);

    static void set_pipe(double value);

    void set_pipe_request(double value);

    double pipe_setting() const;

    static int64_t pipe_key(double value);

    int stage_count() const;

    int64_t plan_chunk(int64_t n) const;

    void force_chunk(int64_t chunk, bool single, bool planned);

    void log_plan(int64_t n, int64_t chunk, int stages) const;

    int64_t chain_experts_streamed() const;

    static void set_ring_override(int slots);

    static void set_ring_budget(int slots, int64_t small_max);

    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool src = true);

    static uint64_t bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                       bool src = true);
    static uint64_t bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                         bool src = true);

    static int64_t ring_max_slots();

    static int64_t ring_default_slots();

    static int64_t ring_cap_for(int64_t old_chunk);

    static int64_t ring_slots_for(int64_t chunk);

    static bool ring_bytes_enabled();

    static size_t slot_guard_bytes();

    static bool nibble_prompt_check(std::string& why);

    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    const PrefillStats& stats() const { return stats_; }

    bool set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err);

    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    void set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows) { tap_layers_ = layers; tap_first_ = first_pos; tap_cap_ = cap_rows; }
    void clear_taps();
    std::function<bool(const float* taps, int64_t rows, int64_t pos0, std::string& err)> on_taps;

    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;

    std::function<bool()> should_stop;

    std::function<bool()> stop_at_chunk;

    std::function<void(int64_t layer, const int32_t* ids, int64_t n)> on_routes;
    int64_t stopped_at() const { return stopped_at_; }

    int64_t kva_floor() const { return kva_floor_; }

    bool reserve_uploads(int64_t T);

    const float* const* embd_rows = nullptr;

    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
        stage_lb_ = layer_begin; stage_le_ = layer_end; next_ = next;
    }

    bool set_stage_helper(Prefill* helper, std::string& err);

    void set_cpu_pool(kernels::cpu::ExpertPool* pool);

    static void arm_cpu_share(bool applies, bool by_default = false);

    bool layer_major_mid() const {
        const Prefill* p = this;
        while (p->next_ != nullptr) p = p->next_;
        return p->lm_mid_;
    }

private:
    static uint64_t bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool owned_pages, bool src);
    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;

    int64_t lm_prepare(int64_t n, std::string& why, int64_t cap = 0);
    int64_t lm_prepare_chain(int64_t n, std::string& why);
    void lm_release_chain();
    bool run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    void lm_release();
    bool lm_mid_ = false;
    bool lm_by_default_ = false;

    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool drain_pipeline(std::string& err);

    int64_t stage_lb_ = 0, stage_le_ = -1;
    std::vector<int> tap_layers_;
    int64_t tap_first_ = 0, tap_cap_ = 0;
    float* tap_dev_ = nullptr;
    Prefill* next_ = nullptr;
    Prefill* helper_ = nullptr;
    bool single_chunk_ = false;
    int64_t stopped_at_ = -1;
    int64_t kva_floor_ = 0;
    bool pipe_chunked_ = false;
    struct ChunkPlan {
        int64_t chunk = 0;
        bool single = false, planned = false;
    };
    ChunkPlan forced_;
    double request_pipe_ = -1.0;
    bool bind_stage_helper(int64_t T);
    const float* hand_in_ = nullptr;

    const void* hand_ev_ = nullptr;
    int hand_pieces_ = 0;

    std::string next_err_;
    std::future<bool> next_run_;
    int hand_buf_ = 0;

    bool carve(std::size_t T, void* alloc);
    void release();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}
