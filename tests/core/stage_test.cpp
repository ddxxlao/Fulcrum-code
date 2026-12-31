#include "hero/kernels/cpu/pool.hpp"

#include <algorithm>
#include <memory>
#include <vector>

using hero::kernels::cpu::ExpertPool;

int main() {
    for (bool host : {false, true}) {
        for (int workers : {1, 3}) {
            auto pool = std::make_unique<ExpertPool>(workers, false, host);
            pool->stage(nullptr, 0);
            constexpr size_t stride = 4097;
            std::vector<uint8_t> src(192 * stride), dst(src.size());
            std::vector<ExpertPool::Copy> copies;
            for (size_t i = 0; i < src.size(); i += stride)
                copies.push_back({dst.data() + i, src.data() + i, stride});
            for (int n : {1, 2, 3, 9, 48, 192, 3, 2, 1}) {
                for (size_t j = 0; j < src.size(); ++j) src[j] = uint8_t(j * 71 + n);
                std::fill(dst.begin(), dst.end(), 0);
                pool->stage(copies.data(), n);
                if (!std::equal(src.begin(), src.begin() + n * stride, dst.begin())) return 1;
                if (!std::all_of(dst.begin() + n * stride, dst.end(), [](uint8_t v) { return !v; })) return 2;
            }
        }
    }
}
