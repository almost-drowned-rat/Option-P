/* diag.h: the diagnosis switches' one reader, list parser and log limit (consolidation A.8). */
#include "ps2host/diag.h"

#include "ps2host/log_queue.h"
#include "ps2host/settings.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <unordered_map>

namespace ps2host {

std::string Diag(const char* name) {
    const std::string set = Setting(std::string("diag.") + name);
    if (!set.empty()) return set;
    std::string env = "PS2HOST_";
    for (const char* p = name; *p; ++p) env += char(std::toupper(static_cast<unsigned char>(*p)));
    const char* value = std::getenv(env.c_str());
    return value ? std::string(value) : std::string();
}

bool DiagOn(const char* name) {
    const std::string v = Diag(name);
    return !v.empty() && v != "0" && v != "off" && v != "false";
}

long long DiagInt(const char* name, long long fallback) {
    const std::string v = Diag(name);
    if (v.empty()) return fallback;
    char* end = nullptr;
    const long long n = std::strtoll(v.c_str(), &end, 0);
    return end == v.c_str() ? fallback : n;
}

DiagList ParseDiagList(const std::string& text, int base) {
    DiagList out;
    auto number = [base](const char*& p, std::uint64_t* v) {
        int b = base;
        if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2, b = 16;
        char* end = nullptr;
        *v = std::strtoull(p, &end, b);
        if (end == p) return false;
        p = end;
        return true;
    };
    const char* p = text.c_str();
    while (*p) {
        while (*p == ' ' || *p == ',') ++p;
        if (!*p) break;
        std::uint64_t lo = 0, hi = 0;
        if (!number(p, &lo)) break;                         // not a number: the rest is ignored, what came is kept
        hi = lo;
        if (*p == '-') {
            ++p;
            if (!number(p, &hi)) break;
            if (hi < lo) std::swap(lo, hi);
        }
        out.ranges.emplace_back(lo, hi);
    }
    return out;
}

DiagList DiagValues(const char* name, int base) { return ParseDiagList(Diag(name), base); }

namespace {
std::mutex g_limit_lock;
std::unordered_map<std::string, int>& Counts() {
    static std::unordered_map<std::string, int> counts;
    return counts;
}
}  // namespace

bool LogLimited(const char* key, int max) {
    int n;
    {
        std::lock_guard<std::mutex> hold(g_limit_lock);
        n = ++Counts()[key];
    }
    if (n <= max) return true;
    if (n == max + 1) LogQueued("[diag] %s: further lines dropped (%d written)", key, max);
    return false;
}

void DiagNote(const char* name, const char* what) {
    static std::mutex lock;
    static std::set<std::string> said;
    {
        std::lock_guard<std::mutex> hold(lock);
        if (!said.insert(name).second) return;
    }
    LogQueued("[diag] %s=%s: %s", name, Diag(name).c_str(), what);
}

}  // namespace ps2host
