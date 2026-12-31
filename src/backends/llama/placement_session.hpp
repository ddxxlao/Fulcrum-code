#pragma once

#include "fulcrum/slot_cache.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <string>

namespace fulcrum {

class PlacementSession {
public:
    static inline thread_local PlacementSession* current = nullptr;

    PlacementSession(TimelineProfile profile, int layers, const std::string& path)
        : profile_(profile), layers_(layers) {
        if (!profile.valid() || layers <= 0) throw std::invalid_argument("invalid execution profile");
        if (!path.empty()) {
            trace_.exceptions(std::ios::failbit | std::ios::badbit);
            trace_.imbue(std::locale::classic());
            trace_.open(path, std::ios::app);
            if (trace_.tellp() == 0)
                trace_ << "step,layer,hits,misses,transfers,expert_bytes,available_bytes,cpu_us,gpu_us,transfer_us,"
                          "cpu_parallel,gpu_parallel,pred_cpu_us,pred_gpu_us,actual_cpu,actual_hits,actual_transfers,uploaded_bytes\n";
            trace_ << std::setprecision(17);
        }
    }

    struct Bind {
        PlacementSession* previous = current;
        explicit Bind(PlacementSession* next) { current = next; }
        ~Bind() { current = previous; }
    };

    const TimelineProfile& profile() const { return profile_; }
    bool decoding() const { return step_ >= 0; }
    void begin_step() { ++step_; next_layer_ = 0; }

    void record(int layer, const Placement& p, size_t hits, size_t cpu, size_t uploads, uint64_t bytes) {
        if (next_layer_ != layer || hits != size_t(p.hits) || cpu + uploads != size_t(p.misses) ||
            uploads != size_t(p.split.transfers) || bytes != uploads * p.expert_bytes)
            throw std::runtime_error("expert dispatch does not match placement");
        ++next_layer_;
        if (!trace_.is_open()) return;
        trace_ << step_ << ',' << layer << ',' << hits << ',' << p.misses << ',' << uploads << ','
               << p.expert_bytes << ',' << p.available_bytes << ',' << profile_.cpu_us << ',' << profile_.gpu_us
               << ',' << profile_.transfer_us << ',' << profile_.cpu_parallel << ',' << profile_.gpu_parallel
               << ',' << p.split.cpu_us << ',' << p.split.gpu_us << ',' << cpu << ',' << hits << ',' << uploads << ','
               << bytes << '\n';
    }

    void finish_step() {
        if (next_layer_ != layers_)
            throw std::runtime_error("incomplete expert placement coverage: " + std::to_string(next_layer_) +
                                     " of " + std::to_string(layers_) + " layers");
        if (trace_.is_open()) trace_.flush();
    }

private:
    TimelineProfile profile_;
    int layers_, next_layer_ = 0;
    int64_t step_ = -1;
    std::ofstream trace_;
};

}
