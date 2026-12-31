#pragma once

#include <ggml-cpp.h>

#include <span>
#include <vector>

namespace fulcrum {

struct ExpertWeights {
    ggml_tensor* gate = nullptr;
    ggml_tensor* up = nullptr;
    ggml_tensor* down = nullptr;
    ggml_tensor* gate_up = nullptr;
};

class ExpertCompute {
public:
    ExpertCompute(bool gpu, int threads);
    ggml_backend_t backend() const { return backend_.get(); }
    void prepare(std::span<const ExpertWeights> experts, const float* input);
    void compute();
    void read(float* output) const;

private:
    ggml_backend_ptr backend_;
    ggml_context_ptr ctx_;
    ggml_backend_buffer_ptr scratch_;
    ggml_cgraph* graph_ = nullptr;
    std::vector<ggml_tensor*> outputs_;
};

}
