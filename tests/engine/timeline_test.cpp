#include "fulcrum/slot_cache.hpp"
#include "fulcrum/native_slots.hpp"
#include "fulcrum/registered_pages.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <random>

using namespace fulcrum;

int main() {
    TimelineProfile p{};
    if (!parse_timeline_profile("3,1,4,1,4", p)) return 1;
    for (const auto* v : {"", "1,2,3", "1,2,3,1,1,", "nan,2,3,1,1", "1,inf,3,1,1", "1,2,0,3,4",
                          "1,2,3,-1,4", "1,2,3,0,4", "1,2,3,1,1.2", "1,2,3,1,2147483648"})
        if (parse_timeline_profile(v, p)) return 2;
    const auto example = timeline_split(p, 1, 2, 4, 8);
    if (example.transfers != 1 || example.cpu_us != 3 || example.gpu_us != 5) return 3;
    if (timeline_split(p, 1, 2, 4, 3).transfers != 0) return 4;
    if (timeline_split({3, 1, 2, 1, 1}, 0, 1, 1, 1).transfers != 0) return 5;
    if (timeline_split(p, 5, 0, 4, 0).gpu_us != 2) return 6;
    if (timeline_split(p, 0, 0, 1, 0).makespan() != 0) return 7;
    if (timeline_split(p, 0, 2, UINT64_MAX, UINT64_MAX).transfers != 1) return 8;
    std::mt19937 gen(45);
    for (int test = 0; test < 5000; ++test) {
        const int hits = gen() % 11, misses = gen() % 11, slots = gen() % 12;
        const TimelineProfile q{double(gen() % 60 + 1), double(gen() % 30 + 1), double(gen() % 50 + 1),
                                int(gen() % 8 + 1), int(gen() % 8 + 1)};
        int expected = 0;
        double best = 1e100;
        for (unsigned mask = 0; mask < (1u << misses); ++mask) {
            int uploads = 0;
            for (auto bits = mask; bits; bits &= bits - 1) ++uploads;
            if (uploads > slots) continue;
            const double cpu = q.cpu_us * std::ceil(double(misses - uploads) / q.cpu_parallel);
            const double gpu = q.gpu_us * std::ceil(double(hits + uploads) / q.gpu_parallel) + uploads * q.transfer_us;
            if (std::max(cpu, gpu) < best) {
                best = std::max(cpu, gpu);
                expected = uploads;
            }
        }
        const auto result = timeline_split(q, hits, misses, 100, slots * 100 + 99);
        if (result.transfers != expected || result.makespan() != best) return 9;
    }

    SlotCache cache;
    cache.init(2, 5, 3);
    int32_t a[]{3,3,3,3,3}, b[]{3,3,3,3,3};
    cache.slot_map = {a,b};
    std::vector<SlotCache::fill> gpu, cpu;
    auto plan = [&](int layer, std::initializer_list<int> ids, const TimelineProfile* profile = nullptr) {
        return cache.plan(layer, {ids.begin(), ids.size()}, 256, profile, 5, gpu, cpu);
    };
    plan(0, {0,0,0,1,2});
    if (gpu.size() != 3 || !cpu.empty()) return 10;
    plan(0, {1,3});
    if (a[0] >= 3 || a[1] >= 3 || a[2] != 3 || a[3] >= 3) return 11;
    const auto both = plan(0, {3,2,4}, &p);
    if (both.hits != 1 || both.available_bytes != 512 || both.split.transfers != 1 ||
        gpu.size() != 1 || cpu.size() != 1 || a[3] >= 3 || a[0] >= 3 || a[1] != 3) return 12;
    const TimelineProfile fast_gpu{100,1,1,1,4};
    const auto full = plan(1, {0,1,2,3,4}, &fast_gpu);
    if (full.hits || full.split.transfers != 3 || cpu.size() != 2 || b[3] == b[4]) return 13;
    for (int s : a) if (s < 3) return 14;
    const auto protected_hits = plan(1, {0,1,2,3}, &fast_gpu);
    if (protected_hits.hits != 3 || protected_hits.available_bytes || !gpu.empty() || cpu.size() != 1) return 15;
    alignas(4096) unsigned char memory[5 * 4096]{};
    static int acquired = 0, released = 0;
    static void* first = nullptr;
    auto acquire = [](void* p, size_t bytes) {
        if (++acquired == 1) first = p;
        return acquired == 1 && bytes == 8192;
    };
    auto release = [](void* p) { if (p == first) ++released; };
    auto add = [&](RegisteredPages& pages) {
        pages.add(memory + 4100, 2);
        pages.add(memory + 31, 8);
        pages.add(memory + 32, 9);
    };
    {
        RegisteredPages pages;
        add(pages);
        if (pages.pin(4096, acquire, release) != 8192 || first != memory || released) return 16;
    }
    if (released != 1) return 17;
    acquired = 0;
    try {
        RegisteredPages pages;
        add(pages);
        pages.add(memory + 4 * 4096, 1);
        pages.pin(4096, acquire, release);
        return 18;
    } catch (const std::runtime_error&) {}
    if (acquired != 2 || released != 2) return 19;
    NativeSlots native;
    const uint64_t sizes[]{8, 16, 8, 32};
    const uint64_t capacities[]{8, 16, 8, 8};
    const int32_t seed[]{0, -1, 2, -1, 1, -1, 3, -1, -1, -1, -1, -1};
    native.init(sizes, 3, seed, capacities);
    const int32_t ids[]{0, 1, 2};
    auto first_fill = native.plan(0, ids, 8, fast_gpu, 3);
    if (first_fill.hits != 2 || first_fill.split.transfers != 1 || first_fill.available_bytes != 8 ||
        native.slot(0, 1) != 3 || native.slot(2, 0) != -1 || native.slot(1, 1) != 1) return 20;
    const auto one = native.plan(2, ids, 8, fast_gpu, 1);
    if (one.available_bytes != 8 || one.split.transfers != 1 || native.slot(2, 0) < 0 ||
        native.slot(2, 1) != -1 || native.slot(2, 2) != -1) return 21;
    if (native.plan(1, ids, 16, fast_gpu, 2).split.transfers || native.slot(1, 1) != 1) return 22;
    if (native.plan(3, ids, 32, fast_gpu, 2).split.transfers || native.slot(3, 0) != -1) return 23;
    if (native.plan(2, ids, 8, fast_gpu, 0).split.transfers) return 24;
    try {
        const uint64_t small[]{8, 15, 8, 8};
        native.init(sizes, 3, seed, small);
        return 25;
    } catch (const std::invalid_argument&) {}
    std::puts("Algorithm 1, 5000 exhaustive placement checks and LFU slot reuse passed");
}
