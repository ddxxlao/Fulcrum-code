#pragma once

#include "hero/core/on_device.hpp"

#include <cstdlib>
#include <utility>
#include <vector>

namespace hero::prefill {

enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write"};
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};

template<int Count>
class PhaseTimer {
    int device_;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;

public:
    bool on;
    double ms[Count] = {};

    explicit PhaseTimer(int device = -1)
        : device_(device), on(std::getenv("HERO_PREFILL_TIMING") != nullptr) {}
    PhaseTimer(const PhaseTimer&) = delete;
    PhaseTimer& operator=(const PhaseTimer&) = delete;

    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }

    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }

    void fold_peer(cudaStream_t stream) {
        if (!on) return;
        const core::OnDevice device(device_);
        cudaStreamSynchronize(stream);
        fold();
    }

    ~PhaseTimer() {
        if (ev.empty()) return;
        const core::OnDevice device(device_);
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};

}
