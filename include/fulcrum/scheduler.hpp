#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace fulcrum {

enum class SplitPolicy { Fixed, Measured, Timeline, TimelineWithContention };

struct SchedulingOptions {
    bool explicit_share = false;
    bool native_pack = true;
    bool multi_gpu = false;
    bool batched = false;
    bool timeline = true;
    bool measured = false;
    bool contention = false;

    constexpr SplitPolicy policy() const {
        if (explicit_share || !native_pack || multi_gpu || batched) return SplitPolicy::Fixed;
        if (!timeline) return measured ? SplitPolicy::Measured : SplitPolicy::Fixed;
        return contention ? SplitPolicy::TimelineWithContention : SplitPolicy::Timeline;
    }
};

struct LayerCosts {
    double a = 0, c = 0, d = 0, p0 = 0;
    double g0 = 0, g = 0, gv = 0;

    int optimal_transfers(int misses, int hits, SplitPolicy policy) const {
        const double contention = policy == SplitPolicy::Timeline ? 0.0 : d;
        const double gpu_base = policy == SplitPolicy::Measured ? g0 : g0 + gv * hits;
        double best = 1e300;
        int transfers = 0;
        for (int i = 0; i <= misses; ++i) {
            const double cpu = i < misses ? a + c * (misses - i) + contention * i : p0;
            const double elapsed = std::max(gpu_base + g * i, cpu);
            if (elapsed < best - 1e-6) {
                best = elapsed;
                transfers = i;
            }
        }
        return transfers;
    }
};

class ExpertScheduler : public LayerCosts {
public:
    bool on = false;
    bool hero = false, hero_contention = false;
    uint32_t explore = 0;

    void configure(SplitPolicy policy) {
        on = policy != SplitPolicy::Fixed;
        hero = policy == SplitPolicy::Timeline || policy == SplitPolicy::TimelineWithContention;
        hero_contention = policy == SplitPolicy::TimelineWithContention;
    }

    void sample(int n_c, int n_p, double p, double gpu, int n_v = 0) {
        if (n_c == 0) mean(p0, np0, p);
        else {
            cpu_fit.add({1.0, double(n_c), double(n_p)}, p);
            ++ncpu;
        }
        gpu_fit.add({1.0, double(n_p)}, gpu);
        timeline_fit.add({1.0, double(n_v), double(n_p)}, gpu);
        ++ngpu;
        ngpu_p += n_p > 0;
    }

    void solve() {
        double x[3];
        if (ncpu >= 8 && solve3(cpu_fit.matrix, cpu_fit.rhs, x)) {
            a = std::max(x[0], 0.0);
            c = std::max(x[1], 0.0);
            d = std::clamp(x[2], 0.0, c);
        }
        if (ngpu < 8 || ngpu_p < 4) return;
        if (hero) {
            if (!solve3(timeline_fit.matrix, timeline_fit.rhs, x)) return;
            g0 = std::max(x[0], 0.0);
            gv = std::max(x[1], 0.0);
            g = std::max(x[2], gv);
        } else {
            const auto& C = gpu_fit.matrix;
            const auto& D = gpu_fit.rhs;
            const double det = C[0][0] * C[1][1] - C[0][1] * C[1][0];
            if (std::abs(det) <= 1e-12) return;
            g0 = std::max((D[0] * C[1][1] - C[0][1] * D[1]) / det, 0.0);
            g = std::max((C[0][0] * D[1] - C[1][0] * D[0]) / det, 0.0);
        }
    }

    bool ready() const { return on && ncpu >= 8 && ngpu_p >= 4; }

    int pick(int nmiss, int fixed, int nhit = 0) {
        const auto mode = !hero ? SplitPolicy::Measured
            : hero_contention ? SplitPolicy::TimelineWithContention : SplitPolicy::Timeline;
        int m = ready() ? optimal_transfers(nmiss, nhit, mode) : fixed;
        if (on && nmiss >= 1 && (++explore & 63u) == 0) m = m == 0 ? 1 : m == nmiss ? nmiss - 1 : m;
        return m;
    }

    int transfers(int misses, int hits, int share, bool enabled, bool minimum_one) {
        if (!enabled || (share <= 0 && !on)) return 0;
        const int count = pick(misses, (misses * std::clamp(share, 0, 256)) >> 8, hits);
        return minimum_one && misses >= 2 ? std::max(count, 1) : count;
    }

private:
    template<int N>
    struct Fit {
        double matrix[N][N] = {}, rhs[N] = {};

        void add(const double (&x)[N], double value) {
            constexpr double decay = 0.995;
            for (int i = 0; i < N; ++i) {
                rhs[i] = decay * rhs[i] + x[i] * value;
                for (int j = 0; j < N; ++j)
                    matrix[i][j] = decay * matrix[i][j] + x[i] * x[j];
            }
        }
    };

    Fit<3> cpu_fit, timeline_fit;
    Fit<2> gpu_fit;
    int np0 = 0;
    uint64_t ncpu = 0, ngpu = 0, ngpu_p = 0;

    static void mean(double& v, int& n, double x) {
        if (n < 16) v += (x - v) / ++n;
        else v += 0.05 * (x - v);
    }

    static bool solve3(const double (&A3)[3][3], const double (&b3)[3], double (&x)[3]) {
        double M[3][4];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) M[i][j] = A3[i][j] + (i == j && i > 0 ? 1e-3 * A3[0][0] : 0.0);
            M[i][3] = b3[i];
        }
        for (int k = 0; k < 3; ++k) {
            int piv = k;
            for (int i = k + 1; i < 3; ++i) if (std::abs(M[i][k]) > std::abs(M[piv][k])) piv = i;
            if (std::abs(M[piv][k]) < 1e-12) return false;
            for (int j = 0; j < 4; ++j) std::swap(M[k][j], M[piv][j]);
            for (int i = 0; i < 3; ++i) {
                if (i == k) continue;
                const double f = M[i][k] / M[k][k];
                for (int j = k; j < 4; ++j) M[i][j] -= f * M[k][j];
            }
        }
        for (int i = 0; i < 3; ++i) x[i] = M[i][3] / M[i][i];
        return true;
    }
};

}
