#include "fulcrum/gguf.hpp"

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        const fulcrum::GgufModel model(argv[1], std::stoi(argv[2]));
        const auto run = [&](std::string& output) {
            return model.complete("The capital of France is", 8, [&](std::string_view piece) {
                output.append(piece);
                return true;
            });
        };
        std::string first, second;
        const auto a = run(first);
        if (first.empty() || (a.result.finish != fulcrum::Finish::Length &&
                              a.result.finish != fulcrum::Finish::StopToken)) return 1;
        int calls = 0;
        const auto b = model.complete("The capital of Germany is", 8, [&](std::string_view) {
            ++calls;
            return false;
        });
        if (b.result.finish != fulcrum::Finish::Cancelled || calls != 1) return 1;
        const auto c = run(second);
        if (first != second || a.result.finish != c.result.finish || a.result.emitted != c.result.emitted ||
            a.prompt_tokens != c.prompt_tokens) return 1;
        std::printf("Repeated completion after cancellation: %s\n", second.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
