#include "hero/program/command_queue.hpp"
#include "hero/platform/aux_cpus.hpp"
#include "hero/platform/thread_name.hpp"

#include <cerrno>
#include <thread>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace hero::program {

static void read_stdin(std::shared_ptr<CommandQueue> queue) {
    hero::platform::name_this_thread("hero-stdin");
    hero::aux_cpus::pin_current_thread();
    std::string pending;
    char chunk[4096];
    for (;;) {
#if defined(_WIN32)
        const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
        const ssize_t n = ::read(0, chunk, sizeof chunk);
        if (n < 0 && errno == EINTR) continue;
#endif
        if (n <= 0) break;
        pending.append(chunk, size_t(n));
        size_t start = 0;
        for (;;) {
            const auto end = pending.find('\n', start);
            if (end == std::string::npos) break;
            queue->push(pending.substr(start, end - start));
            start = end + 1;
        }
        pending.erase(0, start);
    }
    if (!pending.empty()) queue->push(std::move(pending));
    queue->close();
}

std::shared_ptr<CommandQueue> read_commands() {
    auto queue = std::make_shared<CommandQueue>();
    std::thread(read_stdin, queue).detach();
    return queue;
}

}
