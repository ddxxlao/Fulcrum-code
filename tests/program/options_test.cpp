#include "hero/program/options.hpp"
#include "hero/program/request.hpp"

#include <initializer_list>

using namespace hero::program;

static bool request_fields() {
    const char* text = "  temperature=0.75 top_p=0.8 top_k=5 min_p=2 penalty_last_n=-1 seed=42 "
                       "pcie_frac=-1 pin=-2 logit_bias= allowed=3,,4 img_keys=ff,10 file.bin 1,2";
    auto req = parse_request_options(text, 0.25);
    const auto& p = req.sampling;
    if (p.greedy || p.temperature != 0.75f || p.top_p != 0.8f || p.top_k != 5 || p.min_p != 1 ||
        p.penalty_last_n != 0 || p.seed != 42 || req.pcie_frac != 0.0 || req.pin != 0 ||
        !req.logit_bias || !req.logit_bias->empty() || req.allowed != std::vector<int32_t>{3, 4} ||
        req.img_keys != std::vector<uint64_t>{255, 16} || std::string(text) != "file.bin 1,2") return false;
    text = "img_keys=aa,zz unknown=1 1,2";
    auto next = parse_request_options(text, 0.5);
    return next.sampling.greedy && next.sampling.top_p == 1 && next.sampling.temperature == 0 &&
           next.sampling.counter == 0 && !next.pcie_frac && next.spec_min_p == 0.5 && !next.logit_bias &&
           next.img_keys.empty() && next.allowed.empty() && std::string(text) == "1,2";
}

int main() {
    if (!request_fields()) return 1;
    Options options;
    const auto parse = [&](std::initializer_list<const char*> args) {
        options = Options{};
        return parse_options(int(args.size()), args.begin(), options);
    };
    if (parse({"hero", "--tokens", "7,8 9", "--max-new", "23", "--pcie-frac", "0.5",
               "--stop-eos", "--eos-ids", "42,11"}) != ParseStatus::Run) return 1;
    if (options.tokens != std::vector<int64_t>{7, 8, 9} || options.max_new != 23 ||
        options.pcie_frac != 0.5 || !options.stop_eos || options.eos_ids != std::vector<int64_t>{42, 11}) return 1;
    if (parse({"hero", "--serve", "--prefill", "auto:1024", "--expert-cache", "auto"}) != ParseStatus::Run ||
        !options.serve || !options.prefill_auto || options.expert_cache != -1) return 1;
    if (parse({"hero", "--tokens", "1", "--tokens", "2"}) != ParseStatus::Error) return 1;
    if (parse({"hero", "--tokens", "1,-1"}) != ParseStatus::Error || !options.tokens.empty()) return 1;
    if (parse({"hero", "--tokens", "2147483648"}) != ParseStatus::Error) return 1;
    if (parse({"hero", "--max-new"}) != ParseStatus::Error) return 1;
    if (parse({"hero", "--draft", "invalid"}) != ParseStatus::Error) return 1;
    if (parse({"hero", "--help"}) != ParseStatus::Help) return 1;
}
