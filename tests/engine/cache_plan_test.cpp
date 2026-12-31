#include "cache_plan_tests.hpp"

#include <cstdio>

int main() {
    try {
        cache_plan_tests::run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
