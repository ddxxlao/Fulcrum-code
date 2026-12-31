#include "expert_compute.hpp"

#include <ggml-cpu.h>
#include <ggml-cuda.h>

#include <stdexcept>

namespace fulcrum {

ExpertCompute::ExpertCompute(bool gpu, int threads)
    : backend_(gpu ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init()) {
    if (!backend_) throw std::runtime_error(gpu ? "CUDA backend unavailable" : "CPU backend unavailable");
    if (!gpu) ggml_backend_cpu_set_n_threads(backend(), threads);
}

void ExpertCompute::prepare(std::span<const ExpertWeights> experts, const float* input) {
    if (experts.empty() || !experts.front().down || !input)
        throw std::invalid_argument("missing expert or input");
    const auto width = experts.front().down->ne[1];
    const size_t capacity = 16 + 10 * experts.size();
    const auto bytes = ggml_graph_overhead_custom(capacity, false) + ggml_tensor_overhead() * capacity;
    scratch_.reset();
    ctx_.reset(ggml_init({bytes, nullptr, true}));
    if (!ctx_) throw std::bad_alloc();
    auto* ctx = ctx_.get();
    graph_ = ggml_new_graph_custom(ctx, capacity, false);
    auto* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    ggml_set_input(x);
    outputs_.clear();
    auto project = [&](ggml_tensor* weight, ggml_tensor* activation, int64_t rows) {
        if (!weight || !weight->data || !weight->buffer || weight->ne[0] != activation->ne[0] ||
            weight->ne[1] != rows || weight->ne[2] != 1 || weight->ne[3] != 1)
            throw std::invalid_argument("invalid expert matrix");
        auto* result = ggml_mul_mat(ctx, weight, activation);
        if (!ggml_backend_supports_op(backend(), result))
            throw std::runtime_error("unsupported expert matrix type");
        return result;
    };
    for (const auto& expert : experts) {
        if (!expert.down) throw std::invalid_argument("missing down projection");
        const auto hidden = expert.down->ne[0];
        ggml_tensor* intermediate;
        if (expert.gate_up) {
            intermediate = ggml_swiglu(ctx, project(expert.gate_up, x, 2 * hidden));
        } else {
            auto* gate = project(expert.gate, x, hidden);
            auto* up = project(expert.up, x, hidden);
            intermediate = ggml_swiglu_split(ctx, gate, up);
        }
        auto* out = project(expert.down, intermediate, width);
        ggml_set_output(out);
        ggml_build_forward_expand(graph_, out);
        outputs_.push_back(out);
    }
    scratch_.reset(ggml_backend_alloc_ctx_tensors(ctx, backend()));
    if (!scratch_) throw std::runtime_error("expert scratch allocation failed");
    ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
}

void ExpertCompute::compute() {
    if (!scratch_ || ggml_backend_graph_compute(backend(), graph_) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("expert execution failed");
}

void ExpertCompute::read(float* output) const {
    for (const auto* out : outputs_) {
        ggml_backend_tensor_get(out, output, 0, ggml_nbytes(out));
        output += out->ne[0];
    }
}

}
