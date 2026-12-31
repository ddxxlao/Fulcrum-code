#include "fulcrum/gguf.hpp"

#include <llama.h>
#ifdef FULCRUM_SCHEDULED_GGUF
#include "expert_registration.hpp"
#include "placement_session.hpp"
#include <ggml-cpu.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fulcrum {
namespace {

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

std::vector<llama_token> tokenize(const llama_vocab* vocab, std::string_view text) {
    if (text.size() > INT32_MAX) throw std::length_error("prompt is too large");
    const int n = llama_tokenize(vocab, text.data(), int32_t(text.size()), nullptr, 0, true, false);
    if (n >= 0 || n == INT32_MIN) throw std::runtime_error("could not size the prompt");
    std::vector<llama_token> tokens(-n);
    if (llama_tokenize(vocab, text.data(), int32_t(text.size()), tokens.data(), -n, true, false) != -n)
        throw std::runtime_error("tokenization failed");
    return tokens;
}

}

struct GgufModel::Impl {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::vector<int64_t> stops;
    GgufSchedule schedule;
#ifdef FULCRUM_SCHEDULED_GGUF
    RegisteredPages registration;
#endif
};

GgufModel::GgufModel(const std::string& path, int gpu_layers, GgufSchedule schedule) : impl_(std::make_unique<Impl>()) {
    if (path.empty() || gpu_layers < 0) throw std::invalid_argument("invalid GGUF model options");
    static Backend backend;
    auto params = llama_model_default_params();
    params.n_gpu_layers = gpu_layers;
    if (schedule.cache_bytes && (!schedule.profile.valid() || gpu_layers != 0))
        throw std::invalid_argument("scheduled inference needs a profile and automatic GPU placement");
    if (!schedule.cache_bytes && (schedule.profile.valid() || !schedule.trace.empty()))
        throw std::invalid_argument("scheduled inference needs a nonzero cache");
#ifdef FULCRUM_SCHEDULED_GGUF
    const llama_model_tensor_buft_override overrides[] = {
        {"ffn_.*_exps[.]", ggml_backend_cpu_buffer_type()},
        {"per_layer_token_embd[.]", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}
    };
    if (schedule.cache_bytes) {
        params.n_gpu_layers = INT32_MAX;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
        params.tensor_buft_overrides = overrides;
        params.use_extra_bufts = false;
        impl_->schedule = schedule;
    }
#else
    if (schedule.cache_bytes) throw std::invalid_argument("build with FULCRUM_SCHEDULED_GGUF=ON");
#endif
    impl_->model.reset(llama_model_load_from_file(path.c_str(), params));
    if (!impl_->model) throw std::runtime_error("GGUF loading failed");
#ifdef FULCRUM_SCHEDULED_GGUF
    const char* pin = std::getenv("FULCRUM_PIN_EXPERTS");
    if (schedule.cache_bytes && pin && std::string_view(pin) == "1") {
        const char* enabled = std::getenv("GGML_CUDA_REGISTER_HOST");
        if (!enabled || std::string_view(enabled) != "1")
            throw std::invalid_argument("FULCRUM_PIN_EXPERTS=1 requires GGML_CUDA_REGISTER_HOST=1");
        pin_expert_weights(*impl_->model, impl_->registration);
    }
#endif
    const auto* vocab = llama_model_get_vocab(impl_->model.get());
    const auto size = llama_vocab_n_tokens(vocab);
    for (llama_token token = 0; token < size; ++token)
        if (llama_vocab_is_eog(vocab, token)) impl_->stops.push_back(token);
}

GgufModel::~GgufModel() = default;

Completion GgufModel::complete(std::string_view text, int max_new, const Stream& stream, int threads,
                               GgufEvaluation* evaluation) const {
    if (text.empty() || max_new <= 0 || threads <= 0 || !stream)
        throw std::invalid_argument("invalid completion options");
    auto* model = impl_->model.get();
    const auto* vocab = llama_model_get_vocab(model);
    const auto size = llama_vocab_n_tokens(vocab);
    const auto teacher = evaluation ? std::span<const int32_t>(evaluation->teacher) : std::span<const int32_t>{};
    if (!teacher.empty() && (teacher.size() != size_t(max_new) ||
        std::any_of(teacher.begin(), teacher.end(), [size](int32_t t) { return t < 0 || t >= size; })))
        throw std::invalid_argument("expected one valid teacher ID per output position");
    if (evaluation) evaluation->predictions.clear();
    auto input = tokenize(vocab, text);
    const int64_t total = int64_t(input.size()) + max_new;
    if (total > llama_model_n_ctx_train(model)) throw std::length_error("prompt and output exceed model context");
    auto config = llama_context_default_params();
    config.n_ctx = uint32_t(total);
    config.n_batch = std::min(config.n_ctx, 512u);
    config.n_ubatch = config.n_batch;
    config.n_threads = config.n_threads_batch = threads;
#ifdef FULCRUM_SCHEDULED_GGUF
    std::unique_ptr<PlacementSession> session;
    const auto& schedule = impl_->schedule;
    if (schedule.cache_bytes) {
        config.moe_cache_size = schedule.cache_bytes;
        config.moe_cache_cpu_share = 1.0f;
        session = std::make_unique<PlacementSession>(schedule.profile, llama_model_n_layer(model), schedule.trace);
    }
    PlacementSession::Bind bind(session.get());
#endif
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, config), llama_free);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    if (!ctx || !sampler) throw std::runtime_error("could not initialize inference");

#ifdef FULCRUM_HAS_LLAMA_PROCESS
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("could not allocate token batch");
    const auto process = [&](const llama_token* tokens, int32_t count, llama_pos start) {
        llama_batch_ext_clear(batch.get());
        for (int32_t i = 0; i < count; ++i) {
            const auto idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            const llama_pos pos = start + i;
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos)) return false;
        }
        return llama_batch_ext_set_output_logits(batch.get(), count - 1, true) &&
               llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };
#else
    const auto process = [&](llama_token* tokens, int32_t count, llama_pos) {
        return llama_decode(ctx.get(), llama_batch_get_one(tokens, count)) == 0;
    };
#endif

    const std::vector<int64_t> prompt(input.begin(), input.end());
    const int64_t prefix = int64_t(input.size()) - 1;
    for (int64_t i = 0; i < prefix;) {
        const auto count = int32_t(std::min<int64_t>(prefix - i, llama_n_batch(ctx.get())));
        if (!count || !process(input.data() + i, count, llama_pos(i)))
            throw std::runtime_error("prompt prefill failed");
        i += count;
    }
    const auto stops = teacher.empty() ? std::span<const int64_t>(impl_->stops) : std::span<const int64_t>{};
    const fulcrum::Request request{prompt, max_new, llama_n_ctx(ctx.get()), stops, prefix};
    std::vector<double> durations;
    durations.reserve(std::min(max_new, 4096));
    auto decode = [&](const fulcrum::Step& step, int32_t& next) {
        const auto start = std::chrono::steady_clock::now();
        llama_token token = int32_t(step.token);
        if (!teacher.empty() && !step.prompt) token = teacher[size_t(step.position - prefix - 1)];
#ifdef FULCRUM_SCHEDULED_GGUF
        if (session) session->begin_step();
#endif
        if (!process(&token, 1, llama_pos(step.position))) return false;
        next = llama_sampler_sample(sampler.get(), ctx.get(), -1);
#ifdef FULCRUM_SCHEDULED_GGUF
        if (session) session->finish_step();
#endif
        if (!step.prompt)
            durations.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        if (evaluation) evaluation->predictions.push_back(next);
        return next >= 0 && next < size;
    };
    std::vector<char> piece(256);
    auto emit = [&](int32_t token) {
        if (llama_vocab_is_eog(vocab, token)) return true;
        int n = llama_token_to_piece(vocab, token, piece.data(), int(piece.size()), 0, false);
        if (n < 0 && n != INT32_MIN) {
            piece.resize(-n);
            n = llama_token_to_piece(vocab, token, piece.data(), int(piece.size()), 0, false);
        }
        if (n < 0) throw std::runtime_error("could not render token");
        return !n || stream({piece.data(), size_t(n)});
    };
    const auto result = fulcrum::generate(request, decode, emit);
    return {int64_t(input.size()), result, std::move(durations)};
}

}
