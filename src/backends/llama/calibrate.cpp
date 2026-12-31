#include "expert_compute.hpp"
#include "hero/artifact/gguf_split.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>

namespace {

struct Matrix {
    std::string path;
    ggml_type type{};
    int64_t columns{}, rows{}, count{};
    size_t offset{}, bytes{};
};

using Layer = std::array<Matrix, 4>;
constexpr std::array names{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_up_exps.weight"};

std::pair<int, Layer> select_layer(const std::string& model, int wanted) {
    std::map<int, Layer> layers;
    for (const auto& path : hero::gguf_split_paths(model)) {
        gguf_context_ptr metadata(gguf_init_from_file(path.c_str(), {true, nullptr}));
        auto* file = metadata.get();
        if (!file) throw std::runtime_error("cannot read GGUF metadata from " + path);
        for (int64_t i = 0; i < gguf_get_n_tensors(file); ++i) {
            const std::string_view name = gguf_get_tensor_name(file, i);
            if (!name.starts_with("blk.")) continue;
            const auto* end = name.data() + name.size();
            int layer;
            auto [pos, error] = std::from_chars(name.data() + 4, end, layer);
            if (error != std::errc{} || pos == end || *pos != '.' || layer < 0 || (wanted >= 0 && layer != wanted))
                continue;
            const auto it = std::find(names.begin(), names.end(), std::string_view(pos + 1, end));
            if (it == names.end()) continue;
            auto& m = layers[layer][it - names.begin()];
            const auto* ne = gguf_get_tensor_ne(file, i);
            const auto bytes = gguf_get_tensor_size(file, i);
            const auto start = gguf_get_data_offset(file);
            const auto offset = gguf_get_tensor_offset(file, i);
            if (!m.path.empty() || ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 || ne[3] != 1 ||
                !bytes || bytes % ne[2] || offset > std::numeric_limits<size_t>::max() - start)
                throw std::runtime_error("invalid expert tensor " + std::string(name));
            m = {path, gguf_get_tensor_type(file, i), ne[0], ne[1], ne[2], start + offset, bytes / ne[2]};
        }
    }
    std::map<std::array<int, 4>, std::vector<int>> formats;
    for (const auto& [id, layer] : layers) {
        const auto& [gate, up, down, both] = layer;
        if (down.path.empty() || (both.path.empty() && (gate.path.empty() || up.path.empty()))) continue;
        std::array<int, 4> types;
        for (size_t i = 0; i < layer.size(); ++i) types[i] = layer[i].path.empty() ? -1 : int(layer[i].type);
        formats[types].push_back(id);
    }
    if (formats.empty()) throw std::runtime_error("no complete MoE layer found");
    auto best = std::max_element(formats.begin(), formats.end(), [](const auto& a, const auto& b) {
        return a.second.size() < b.second.size();
    });
    return *layers.find(best->second.front());
}

struct Weights {
    ggml_context_ptr context{ggml_init({8 * ggml_tensor_overhead(), nullptr, true})};
    ggml_backend_buffer_ptr buffer;
    std::array<ggml_tensor*, 4> tensors{};
    size_t bytes = 0;

    Weights(const Layer& layer, ggml_backend_t backend) {
        if (!context) throw std::bad_alloc();
        for (size_t i = 0; i < layer.size(); ++i) {
            const auto& m = layer[i];
            if (m.path.empty() || (i < 2 && !layer[3].path.empty())) continue;
            if (m.count != layer[2].count) throw std::runtime_error("inconsistent expert counts");
            tensors[i] = ggml_new_tensor_2d(context.get(), m.type, m.columns, m.rows);
            if (ggml_nbytes(tensors[i]) != m.bytes) throw std::runtime_error("invalid expert stride");
            bytes += m.bytes;
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
        if (!buffer) throw std::runtime_error("weight allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    void load(const Layer& layer) {
        for (size_t i = 0; i < layer.size(); ++i) {
            if (!tensors[i]) continue;
            const auto& m = layer[i];
            std::ifstream file(m.path, std::ios::binary);
            if (!file.seekg(m.offset).read(static_cast<char*>(tensors[i]->data), m.bytes))
                throw std::runtime_error("cannot read expert from " + m.path);
        }
    }

    fulcrum::ExpertWeights expert() const { return {tensors[0], tensors[1], tensors[2], tensors[3]}; }
};

template<class F>
double median_us(F operation) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 51> samples;
    for (int i = 0; i < 10; ++i) operation();
    for (auto& sample : samples) {
        const auto start = Clock::now();
        operation();
        sample = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::sort(samples.begin(), samples.end());
    const double median = samples[samples.size() / 2];
    if (!(median > 0)) throw std::runtime_error("invalid timer sample");
    return median;
}

void calibrate(const std::string& model, int threads, int wanted) {
    const auto [id, layer] = select_layer(model, wanted);
    fulcrum::ExpertCompute cpu(false, threads), gpu(true, threads);
    Weights host(layer, cpu.backend()), device(layer, gpu.backend());
    host.load(layer);
    std::vector<float> input(layer[2].rows), reference(input.size()), actual(input.size());
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(0.37 * i);
    const auto transfer = median_us([&] {
        for (size_t i = 0; i < layer.size(); ++i)
            if (host.tensors[i]) ggml_backend_tensor_set(device.tensors[i], host.tensors[i]->data, 0, layer[i].bytes);
        ggml_backend_synchronize(gpu.backend());
    });
    const std::array cpu_weights{host.expert()}, gpu_weights{device.expert()};
    cpu.prepare(cpu_weights, input.data());
    gpu.prepare(gpu_weights, input.data());
    const auto cpu_us = median_us([&] { cpu.compute(); });
    const auto gpu_us = median_us([&] { gpu.compute(); });
    cpu.read(reference.data());
    gpu.read(actual.data());
    double norm = 0, error = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        norm += double(reference[i]) * reference[i];
        const double delta = double(reference[i]) - actual[i];
        error += delta * delta;
    }
    if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(error))
        throw std::runtime_error("invalid expert output");
    std::printf("layer=%d expert=0 n_embd=%lld n_ff=%lld threads=%d bytes=%zu relative_l2=%.6g",
                id, (long long)layer[2].rows, (long long)layer[2].columns, threads, host.bytes, std::sqrt(error / norm));
    for (size_t i = 0; i < layer.size(); ++i)
        if (host.tensors[i]) std::printf(" %s=%s", names[i], ggml_type_name(layer[i].type));
    std::printf("\ncpu_us=%.6f gpu_us=%.6f transfer_us=%.6f P=1 Q=1\nprofile=%.6f,%.6f,%.6f,1,1\n",
                cpu_us, gpu_us, transfer, cpu_us, gpu_us, transfer);
}

}

int main(int argc, char** argv) {
    try {
        std::string model;
        int threads = 8, layer = -1;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--help") {
                std::puts("fulcrum-calibrate --model FIRST.gguf [--threads N] [--layer N]");
                return 0;
            }
            if (++i == argc) throw std::invalid_argument("missing value for " + flag);
            if (flag == "--model") { model = argv[i]; continue; }
            const std::string_view value = argv[i];
            int n;
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, n);
            if (result.ec != std::errc{} || result.ptr != end || n < 0)
                throw std::invalid_argument("invalid integer for " + flag);
            if (flag == "--threads" && n > 0 && n <= GGML_MAX_N_THREADS) threads = n;
            else if (flag == "--layer") layer = n;
            else throw std::invalid_argument("invalid argument " + flag);
        }
        if (model.empty()) throw std::invalid_argument("--model is required");
        calibrate(model, threads, layer);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fulcrum-calibrate: %s\n", e.what());
        return 1;
    }
}
