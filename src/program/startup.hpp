#pragma once

#include "hero/program/options.hpp"
#include "hero/kernels/rope_scaling.hpp"
#include <cstdint>
#include <vector>

namespace hero::core { struct TimelineDispatch; struct ModelGeometry; }

namespace hero::program {

struct DevicePlan {
    int primary = 0;
    int remote[3] = {1, 2, 3};
    std::vector<int64_t> cuts;
    std::vector<int> devices;
    bool automatic = false;
    bool own_buffers = false;

    bool same_device() const { return !automatic && devices.size() == 1 && devices.front() == 0; }
    bool distributed() const { return !devices.empty() && !same_device(); }

    void use_primary_only() {
        automatic = false;
        devices.clear();
        cuts.clear();
    }
};

bool configure_process(int argc, char** argv);
int configure_runtime(Options& o);
int configure_timeline(Options& o, hero::core::TimelineDispatch& timeline, const char* profile, const char* trace);
int configure_devices(Options& o, DevicePlan& plan);
int configure_model(Options& o, hero::kernels::RopeScaling& rope, bool scheduled, bool distributed);
int activate_devices(const DevicePlan& plan, const Options& o, bool early_remote);
void configure_nibbles(Options& o);

bool load_control_vectors(const Options& o, const hero::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err);

}
