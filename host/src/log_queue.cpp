// Log lines from hot paths through one writer thread (ps2host/log_queue.h).
#include "ps2host/log_queue.h"

#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ps2host {
namespace {

struct Queue {
    std::mutex lock;
    std::condition_variable work, done;
    std::vector<std::string> lines;
    unsigned long long queued = 0, written = 0;
    std::once_flag started;
};

Queue& Q() {
    static Queue* q = new Queue;        // never destroyed: the writer thread may outlive static destruction
    return *q;
}

void Writer() {
    Queue& q = Q();
    for (;;) {
        std::vector<std::string> lines;
        {
            std::unique_lock<std::mutex> hold(q.lock);
            q.work.wait(hold, [&] { return !q.lines.empty(); });
            lines.swap(q.lines);
        }
        for (const std::string& line : lines) std::fputs(line.c_str(), stderr);
        std::fflush(stderr);
        {
            std::lock_guard<std::mutex> hold(q.lock);
            q.written += lines.size();
        }
        q.done.notify_all();
    }
}

}  // namespace

void LogQueued(const char* format, ...) {
    char text[1024];
    va_list args;
    va_start(args, format);
    const int n = std::vsnprintf(text, sizeof text - 1, format, args);
    va_end(args);
    std::string line(text, n < 0 ? 0 : (n < int(sizeof text) - 1 ? std::size_t(n) : sizeof text - 2));
    line += '\n';
    Queue& q = Q();
    std::call_once(q.started, [] { std::thread(Writer).detach(); });
    {
        std::lock_guard<std::mutex> hold(q.lock);
        q.lines.push_back(std::move(line));
        ++q.queued;
    }
    q.work.notify_one();
}

void FlushLogQueue() {
    Queue& q = Q();
    std::unique_lock<std::mutex> hold(q.lock);
    const unsigned long long target = q.queued;
    q.done.wait(hold, [&] { return q.written >= target; });
}

}  // namespace ps2host
