#pragma once

#include "hero/kernels/sampler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace hero::program {

struct RequestOptions {
    kernels::SamplerParams sampling;
    std::optional<std::string> logit_bias;
    std::optional<double> pcie_frac;
    std::vector<int32_t> allowed;
    std::vector<uint64_t> img_keys;
    int cvec = 1;
    int logprobs = -1;
    bool ckpt = true;
    bool prefill_only = false;
    int64_t pin = 0;
    double spec_min_p;
    double pipe = -1.0;
    int aux_cpus = -1;

    explicit RequestOptions(double min_p) : spec_min_p(min_p) {
        sampling.temperature = 0.0f;
        sampling.top_p = 1.0f;
        sampling.greedy = true;
    }
};

inline std::vector<uint64_t> parse_image_keys(const char* value) {
    std::vector<uint64_t> keys;
    while (*value) {
        char* end = nullptr;
        const auto key = std::strtoull(value, &end, 16);
        if (end == value || (*end && *end != ',')) return {};
        keys.push_back(key);
        value = *end ? end + 1 : end;
    }
    return keys;
}

inline void parse_request_field(RequestOptions& req, const std::string& key, const char* value) {
    auto& p = req.sampling;
    if (key == "logit_bias") req.logit_bias = value;
    else if (key == "cvec") req.cvec = std::atoi(value);
    else if (key == "ckpt") req.ckpt = std::atoi(value) != 0;
    else if (key == "prefill") req.prefill_only = std::atoi(value) != 0;
    else if (key == "pin") req.pin = std::max<long long>(0, std::atoll(value));
    else if (key == "temperature") p.temperature = std::strtof(value, nullptr);
    else if (key == "top_p") p.top_p = std::strtof(value, nullptr);
    else if (key == "top_k") p.top_k = std::atoi(value);
    else if (key == "logprobs") req.logprobs = std::atoi(value);
    else if (key == "allowed") {
        while (*value) {
            if (*value != ',') req.allowed.push_back(std::atoi(value));
            while (*value && *value != ',') ++value;
            if (*value) ++value;
        }
    } else if (key == "min_p") p.min_p = std::clamp(std::strtof(value, nullptr), 0.0f, 1.0f);
    else if (key == "penalty_last_n") p.penalty_last_n = std::max(0, std::atoi(value));
    else if (key == "penalty_repeat") p.penalty_repeat = std::strtof(value, nullptr);
    else if (key == "penalty_freq") p.penalty_freq = std::strtof(value, nullptr);
    else if (key == "penalty_present") p.penalty_present = std::strtof(value, nullptr);
    else if (key == "seed") p.seed = std::strtoull(value, nullptr, 10);
    else if (key == "pcie_frac") req.pcie_frac = std::clamp(std::strtof(value, nullptr), 0.0f, 1.0f);
    else if (key == "spec_min_p") req.spec_min_p = std::clamp(std::strtof(value, nullptr), 0.0f, 1.0f);
    else if (key == "pipe") req.pipe = std::max(0.0, double(std::strtof(value, nullptr)));
    else if (key == "aux_cpus") req.aux_cpus = std::atoi(value) != 0;
    else if (key == "img_keys") req.img_keys = parse_image_keys(value);
}

inline RequestOptions parse_request_options(const char*& input, double spec_min_p) {
    RequestOptions req(spec_min_p);
    while (input) {
        while (*input == ' ') ++input;
        const char* end = input;
        while (*end && *end != ' ') ++end;
        const char* eq = std::find(input, end, '=');
        if (eq == end) break;
        const std::string value(eq + 1, end);
        parse_request_field(req, std::string(input, eq), value.c_str());
        input = end;
    }
    req.sampling.greedy = req.sampling.temperature <= 0.0f;
    return req;
}

}
