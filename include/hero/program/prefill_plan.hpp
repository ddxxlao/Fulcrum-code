#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <string>
#include <vector>

namespace hero::program::prefill_plan {

constexpr double kGiB = 1073741824.0;

struct Host {
    uint64_t page_cache = 0;
    double h2d_gbps = 12.0;
    double ssd_gbps = 0.45;
    double compute_tok_s = 1200;
    double ring_loss = 0.05;
};

struct Tier {
    uint64_t experts_total = 0;
    uint64_t gpu_cache = 0;
    uint64_t file_tier = 0;
    uint64_t extra_file = 0;
};

struct Option {
    int64_t chunk = 0;
    int64_t ring = 0;
    int64_t ring_full = 0;
    uint64_t lend_bytes = 0;
    uint64_t lend_kept = 0;
};

struct Cost {
    Option opt;
    double file_set = 0;
    double miss = 0;
    double read_bytes = 0;
    double seconds = 0;
    int64_t chunks = 0;
    bool fits = false;
};

inline double miss_share(double r) {
    if (r <= 0.85) return 0.0;
    if (r <= 1.00) return 0.40 * (r - 0.85) / 0.15;
    if (r <= 1.12) return 0.40 + 0.35 * (r - 1.00) / 0.12;
    if (r <= 1.30) return 0.75 + 0.25 * (r - 1.12) / 0.18;
    return 1.0;
}

inline Cost price(const Host& h, const Tier& t, int64_t tokens, const Option& o) {
    Cost c;
    c.opt = o;
    c.chunks = o.chunk > 0 ? (tokens + o.chunk - 1) / o.chunk : 1;
    const uint64_t unbacked = o.lend_bytes > o.lend_kept ? o.lend_bytes - o.lend_kept : 0;
    c.file_set = (double) t.file_tier + (double) unbacked + (double) t.extra_file;
    const double r = h.page_cache > 0 ? c.file_set / (double) h.page_cache : 1e9;
    c.miss = h.page_cache > 0 ? miss_share(r) : 1.0;
    c.fits = h.page_cache > 0 && r <= 0.85;
    c.read_bytes = (double) c.chunks * c.file_set * c.miss;

    const double stream = std::max(0.0, (double) t.experts_total - (double) t.gpu_cache + (double) o.lend_bytes);
    double ring_pen = 1.0;
    if (o.ring_full > 16 && o.ring < o.ring_full)
        ring_pen = 1.0 + h.ring_loss * (1.0 - (double) (o.ring - 16) / (double) (o.ring_full - 16));
    const double compute = (double) tokens / h.compute_tok_s * ring_pen;
    c.seconds = compute + (double) c.chunks * stream / (h.h2d_gbps * 1e9) + c.read_bytes / (h.ssd_gbps * 1e9);
    return c;
}

struct Pick {
    Cost best, baseline;
    bool changed = false;
};

inline Pick choose(const Host& h, const Tier& t, int64_t tokens, const std::vector<Option>& options, size_t baseline,
                   double min_gain = 0.05, double min_save_s = 2.0) {
    Pick p;
    p.baseline = price(h, t, tokens, options.at(baseline));
    p.best = p.baseline;
    for (size_t i = 0; i < options.size(); ++i) {
        if (i == baseline) continue;
        const Cost c = price(h, t, tokens, options[i]);
        if (c.seconds < p.best.seconds - 1e-9 ||
            (std::abs(c.seconds - p.best.seconds) <= 1e-9 && c.opt.chunk > p.best.opt.chunk))
            p.best = c;
    }
    p.changed = p.best.opt.chunk != p.baseline.opt.chunk || p.best.opt.ring != p.baseline.opt.ring;
    if (p.changed && !(p.baseline.seconds - p.best.seconds >= min_gain * p.baseline.seconds &&
                       p.baseline.seconds - p.best.seconds >= min_save_s)) {
        p.best = p.baseline;
        p.changed = false;
    }
    return p;
}

inline int64_t request_chunk(int64_t tokens, int64_t max_chunk) {
    if (tokens <= 0 || max_chunk <= 0) return 0;
    const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                ? tokens
                                : ((tokens + 255) / 256) * 256;
    return std::min(max_chunk, rounded);
}

inline int64_t equal_chunk(int64_t tokens, int64_t cap, int64_t stream_min) {
    if (tokens <= 0 || cap <= 0) return 0;
    const int64_t n = tokens / cap + (tokens % cap != 0);
    const int64_t last = tokens - (n - 1) * cap;
    if (n <= 1 || last < stream_min) return request_chunk(tokens, cap);
    return request_chunk(tokens / n + (tokens % n != 0), cap);
}

template<class Fits>
inline int64_t biggest_chunk(int64_t ceiling, Fits&& ok) {
    if (ceiling < 256) return 0;
    int64_t lo = 1, hi = ceiling / 256, best = 0;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
    }
    return best;
}

inline int64_t balanced_chunk(int64_t tokens, int64_t cap, int64_t plan) {
    if (tokens <= 0 || cap <= 0) return 0;
    const int64_t one = (tokens + 255) / 256 * 256;
    if (plan <= 0 || plan >= cap || one <= cap) return std::min(one, cap);

    const int64_t n = (tokens + plan - 1) / plan;
    int64_t c = std::min((tokens + n - 1) / n + 255, plan + 255) / 256 * 256, best = c;
    double best_tail = -1;
    for (int k = 0; k < 8 && c >= 256; ++k, c -= 256) {
        const int64_t nn = (tokens + c - 1) / c, tail = tokens - (nn - 1) * c;
        if (tail * 5 >= c * 2) return c;
        if ((double) tail / (double) c > best_tail) { best_tail = (double) tail / (double) c; best = c; }
    }
    return best;
}

inline std::string describe(const Pick& p, const Host& h, int64_t tokens) {
    char b[768];
    const Cost& c = p.best;
    if (!p.changed) {
        std::snprintf(b, sizeof b,
                      "hero: prefill plan: chunk %lld, ring %lld kept: file set %.1f GiB %s page cache %.1f GiB -> about %.1f GB "
                      "read from the drive per %lld-token prompt (%lld chunks)%s",
                      (long long) c.opt.chunk, (long long) c.opt.ring, c.file_set / kGiB,
                      c.fits ? "fits the" : "does not fit the", (double) h.page_cache / kGiB, c.read_bytes / 1e9,
                      (long long) tokens, (long long) c.chunks,
                      c.fits ? "" : "; no option does better (the set cannot fit: fewest passes win)");
    } else {
        const Cost& o = p.baseline;
        std::snprintf(b, sizeof b,
                      "hero: prefill plan: chunk %lld -> %lld, ring %lld -> %lld: today's choice has a %.1f GiB file set "
                      "against a %.1f GiB page cache (about %.1f GB read from the drive per %lld-token prompt, %.0f s); this one "
                      "%.1f GiB, about %.1f GB read, %.0f s. --prefill N keeps your own chunk",
                      (long long) o.opt.chunk, (long long) c.opt.chunk, (long long) o.opt.ring, (long long) c.opt.ring,
                      o.file_set / kGiB, (double) h.page_cache / kGiB, o.read_bytes / 1e9, (long long) tokens, o.seconds,
                      c.file_set / kGiB, c.read_bytes / 1e9, c.seconds);
    }
    return b;
}

}
