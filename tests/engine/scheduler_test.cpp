#include "fulcrum/calibration.hpp"
#include "fulcrum/scheduler.hpp"

#include <cstdio>

using namespace fulcrum;

static_assert(SchedulingOptions{}.policy() == SplitPolicy::Timeline);
static_assert(SchedulingOptions{.batched = true}.policy() == SplitPolicy::Fixed);
static_assert(SchedulingOptions{.explicit_share = true}.policy() == SplitPolicy::Fixed);
static_assert(SchedulingOptions{.native_pack = false}.policy() == SplitPolicy::Fixed);
static_assert(SchedulingOptions{.multi_gpu = true}.policy() == SplitPolicy::Fixed);
static_assert(SchedulingOptions{.timeline = false}.policy() == SplitPolicy::Fixed);
static_assert(SchedulingOptions{.timeline = false, .measured = true}.policy() == SplitPolicy::Measured);
static_assert(SchedulingOptions{.contention = true}.policy() == SplitPolicy::TimelineWithContention);

int main() {
    ExpertScheduler model;
    if (model.transfers(9, 1, 128, true, false) != 4) return 1;
    if (model.transfers(2, 8, 32, true, true) != 1) return 1;
    if (model.transfers(2, 8, 0, true, true) != 0) return 1;
    model.configure(SplitPolicy::Measured);
    for (int i = 1; i <= 64; ++i)
        if (model.pick(5, 0, 0) != (i == 64 ? 1 : 0)) return 1;
    for (int i = 0; i < 256; ++i) {
        const int cpu = 1 + i % 5, transfer = (i / 5) % 6;
        model.sample(cpu, transfer, 0.1 + 0.2 * cpu + 0.01 * transfer, 0.1 + 0.1 * transfer, i % 9);
    }
    model.solve();
    if (!model.ready() || std::abs(model.c - 0.2) > 0.001 || std::abs(model.g - 0.1) > 0.001) return 1;
    if (model.pick(6, 0, 0) != 4 || model.pick(6, 0, 500) != 4) return 1;
    if (model.transfers(10, 5, 256, false, true) != 0) return 1;
    model.on = false;
    if (model.ready() || model.pick(6, 3, 0) != 3) return 1;
    model.on = true;
    if (!model.ready()) return 1;
    if (share_units(-0.2) != 0 || share_units(0.55) != 141 || share_units(2.0) != 256) return 1;
    if (pcie_frac_for_gbps(10, 0.6) != 0.3 || pcie_frac_for_gbps(0, 0.6) != 0.6) return 1;
    ShareCalibration calibration;
    calibration.on = true;
    calibration.link_gbps = 10.0;
    calibration.blob_bytes = 1e6;
    double us = 0, rate = 0;
    for (int i = 1; i < 48; ++i)
        if (calibration.window(i, i * 10, 0.55, &us, &rate) >= 0) return 1;
    if (calibration.window(48, 480, 0.55, &us, &rate) != 0.35 || us != 100 || std::abs(rate - 10.0) > 1e-8) return 1;
    std::puts("Scheduler policies and calibration passed");
}
