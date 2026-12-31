#include "hero/prefill/prefill.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace hero::prefill {

namespace {
double g_pipe = -1.0;

int64_t ratio_tokens(double ratio) {
    return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0;
}
}

double Prefill::pipe_setting() const {
    if (request_pipe_ >= 0.0) return request_pipe_;
    if (g_pipe >= 0.0) return g_pipe;
    static const double env = [] {
        const char* v = std::getenv("HERO_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    return env;
}

void Prefill::set_pipe(double value) { g_pipe = value; }

void Prefill::set_pipe_request(double value) { request_pipe_ = value; }

int64_t Prefill::pipe_key(double value) { return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value); }

int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {

        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min_tokens()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + 511) / 512)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(512, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}

int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}

int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_setting();
    const int stages = stage_count();
    if (pipe <= 0.0 || hand_in_ != nullptr || stages < 2) return 0;
    return pipeline_chunk(n, chunk(), stages, pipe > 1.0 ? pipe : 0.0);
}

void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    forced_ = {chunk, single, planned};
}

void Prefill::log_plan(int64_t n, int64_t chunk, int stages) const {
    const double pipe = pipe_setting();
    std::fprintf(stderr, "hero prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                            : "1: today's chunk count, evened out");
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

}
