#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fulcrum {

class RegisteredPages {
public:
    RegisteredPages() = default;
    RegisteredPages(const RegisteredPages&) = delete;
    RegisteredPages& operator=(const RegisteredPages&) = delete;

    void add(const void* data, size_t bytes) {
        const auto start = reinterpret_cast<uintptr_t>(data);
        if (!data || !bytes || bytes > UINTPTR_MAX - start || release_)
            throw std::invalid_argument("invalid weight mapping");
        ranges_.emplace_back(start, start + bytes);
    }

    uint64_t pin(int64_t page_size, bool (*acquire)(void*, size_t), void (*release)(void*)) {
        if (page_size <= 0 || ranges_.empty() || !acquire || !release || release_)
            throw std::invalid_argument("invalid host registration");
        const auto page = uintptr_t(page_size);
        for (auto& [start, end] : ranges_) {
            if (end > UINTPTR_MAX - (page - 1)) throw std::overflow_error("invalid weight range");
            start = start / page * page;
            end = ((end + page - 1) / page) * page;
        }
        std::sort(ranges_.begin(), ranges_.end());
        addresses_.reserve(ranges_.size());
        release_ = release;
        uint64_t bytes = 0;
        for (size_t i = 0; i < ranges_.size();) {
            auto [start, end] = ranges_[i++];
            while (i < ranges_.size() && ranges_[i].first <= end) end = std::max(end, ranges_[i++].second);
            auto* p = reinterpret_cast<void*>(start);
            if (!acquire(p, end - start)) throw std::runtime_error("cannot pin mapped expert weights");
            addresses_.push_back(p);
            bytes += end - start;
        }
        return bytes;
    }

    ~RegisteredPages() {
        for (auto* p : addresses_) release_(p);
    }

private:
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges_;
    std::vector<void*> addresses_;
    void (*release_)(void*) = nullptr;
};

}
