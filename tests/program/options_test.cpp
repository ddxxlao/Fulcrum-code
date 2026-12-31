#include "hero/program/options.hpp"

#include <initializer_list>

using namespace hero::program;

int main() {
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
