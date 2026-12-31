#include "fulcrum/gguf.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

struct Options {
    const char* model = nullptr;
    const char* teacher = nullptr;
    const char* record = nullptr;
    std::string_view prompt;
    int max_new = 32;
    int gpu_layers = 0;
    int threads = 4;
    fulcrum::GgufSchedule schedule;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string_view value = argv[i];
        if (flag == "--model") options.model = argv[i];
        else if (flag == "--teacher-ids") options.teacher = argv[i];
        else if (flag == "--record-ids") options.record = argv[i];
        else if (flag == "--prompt") options.prompt = value;
        else if (flag == "--trace") options.schedule.trace = value;
        else if (flag == "--profile") {
            if (!fulcrum::parse_timeline_profile(argv[i], options.schedule.profile))
                throw std::invalid_argument("expected CPU_US,GPU_US,TRANSFER_US,P,Q");
        }
        else {
            int number = 0;
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, number);
            if (result.ec != std::errc{} || result.ptr != end || number < 0)
                throw std::invalid_argument("invalid integer for " + flag);
            if (flag == "--max-new" && number > 0) options.max_new = number;
            else if (flag == "--cache-mib" && number > 0) options.schedule.cache_bytes = uint64_t(number) << 20;
            else if (flag == "--gpu-layers") options.gpu_layers = number;
            else if (flag == "--threads" && number > 0) options.threads = number;
            else throw std::invalid_argument("invalid argument " + flag);
        }
    }
    if (!options.model || !*options.model || options.prompt.empty())
        throw std::invalid_argument("--model and --prompt are required");
    return options;
}

int run(const Options& options) {
    fulcrum::GgufEvaluation evaluation;
    auto& ids = evaluation.teacher;
    if (options.teacher) {
        std::ifstream input(options.teacher);
        std::string field;
        while (input >> field) {
            if (ids.size() >= size_t(options.max_new)) throw std::invalid_argument("too many teacher IDs");
            int32_t id;
            const auto end = field.data() + field.size();
            const auto parsed = std::from_chars(field.data(), end, id);
            if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0)
                throw std::invalid_argument("invalid teacher ID");
            ids.push_back(id);
        }
        if (!input.eof() || ids.size() != size_t(options.max_new)) throw std::invalid_argument("invalid teacher IDs");
    }
    const fulcrum::GgufModel model(options.model, options.gpu_layers, options.schedule);
    auto write = [](std::string_view piece) {
        return std::fwrite(piece.data(), 1, piece.size(), stdout) == piece.size() && std::fflush(stdout) == 0;
    };
    auto [prompt_tokens, result, times] = model.complete(options.prompt, options.max_new, write, options.threads,
        options.teacher || options.record ? &evaluation : nullptr);
    if (result.finish != fulcrum::Finish::Length && result.finish != fulcrum::Finish::StopToken)
        throw std::runtime_error("generation failed at position " + std::to_string(result.next_position));
    std::putchar('\n');
    if (options.record) {
        std::ofstream out(options.record);
        for (auto id : evaluation.predictions) out << id << '\n';
        out.close();
        if (!out) throw std::runtime_error("cannot write token IDs");
    }
    if (options.teacher) {
        size_t different = 0;
        for (size_t i = 0; i < ids.size(); ++i) different += ids[i] != evaluation.predictions.at(i);
        std::fprintf(stderr, "teacher_tokens=%zu differences=%zu\n", ids.size(), different);
    }
    if (!times.empty()) {
        const double ms = std::accumulate(times.begin(), times.end(), 0.0);
        std::sort(times.begin(), times.end());
        std::fprintf(stderr, "decode_steps=%zu decode_ms=%.3f tok_s=%.4f p50_ms=%.3f p99_ms=%.3f\n",
                     times.size(), ms, 1000.0 * times.size() / ms, times[(times.size() - 1) / 2],
                     times[(99 * times.size() - 1) / 100]);
    }
    std::fprintf(stderr, "fulcrum-gguf backend=%s prompt=%lld generated=%lld finish=%s\n",
                 options.schedule.cache_bytes ? "fulcrum-timeline" : "llama.cpp",
                 (long long)prompt_tokens, (long long)result.emitted, result.finish == fulcrum::Finish::Length ? "length" : "stop");
    return 0;
}

}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts("fulcrum-gguf --model FIRST.gguf --prompt TEXT [--max-new N] [--threads N] [--gpu-layers N | --profile CPU_US,GPU_US,TRANSFER_US,P,Q --cache-mib N [--trace CSV]] [--teacher-ids FILE] [--record-ids FILE]");
        return 0;
    }
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fulcrum-gguf: %s\n", e.what());
        return 1;
    }
}
