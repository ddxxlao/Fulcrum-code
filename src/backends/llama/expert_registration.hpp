#pragma once

#include "fulcrum/registered_pages.hpp"
#include "llama-model.h"

#include <ggml-cuda.h>

#include <cstdio>
#include <unistd.h>

namespace fulcrum {

inline void pin_expert_weights(const llama_model& model, RegisteredPages& pages) {
    for (const auto& layer : model.layers) {
        for (const auto* t : {layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_gate_up_exps, layer.ffn_down_exps}) {
            if (t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer))
                pages.add(t->data, ggml_nbytes(t));
        }
    }
    const auto bytes = pages.pin(::sysconf(_SC_PAGESIZE), ggml_backend_cuda_register_host_buffer,
                                 ggml_backend_cuda_unregister_host_buffer);
    std::fprintf(stderr, "Fulcrum registered %.2f MiB of mapped expert weights\n", bytes / 1048576.0);
}

}
