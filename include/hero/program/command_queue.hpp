#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace hero::program {

class CommandQueue {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::string> lines_;
    std::atomic<bool> stop_{false};
    bool closed_ = false;

public:
    bool stopped() const { return stop_.load(); }
    void reset_stop() { stop_.store(false); }

    void push(std::string line) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "STOP") {
            stop_.store(true);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            lines_.push_back(std::move(line));
        }
        changed_.notify_one();
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }

    bool next(std::string& line, bool block) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (block) changed_.wait(lock, [&] { return closed_ || !lines_.empty(); });
        if (lines_.empty()) return false;
        line = std::move(lines_.front());
        lines_.pop_front();
        return true;
    }

    void finish_read(std::atomic<bool>& done) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done.store(true, std::memory_order_release);
        }
        changed_.notify_all();
    }

    template<class Stop, class Yield>
    size_t controls(Stop stop_slot, Yield take_yield, const std::atomic<bool>* wait = nullptr, size_t seen = 0) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (wait) {
            changed_.wait_for(lock, std::chrono::milliseconds(2), [&] {
                return wait->load(std::memory_order_acquire) || lines_.size() != seen;
            });
        }
        for (auto it = lines_.begin(); it != lines_.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                stop_slot(std::atoi(it->c_str() + 6));
            } else if (it->rfind("BYIELD ", 0) != 0 || !take_yield(std::atoi(it->c_str() + 7))) {
                ++it;
                continue;
            }
            it = lines_.erase(it);
        }
        return lines_.size();
    }
};

std::shared_ptr<CommandQueue> read_commands();

}
