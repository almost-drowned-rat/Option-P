// The "all ports" rules' run-time side: what a port declared and how its RECOMP OPTIONS look from a clean folder
// (ps2host/conformance.h; tools/conformance.py reads the dump).
#include "ps2host/conformance.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

#include "ps2host/recomp_options.h"
#include "ps2host/settings.h"

namespace ps2host {
namespace conformance {
namespace {

std::mutex& Lock() {
    static std::mutex lock;
    return lock;
}

std::map<std::string, std::string>& Declared() {
    static std::map<std::string, std::string> declared;
    return declared;
}

const char* KindName(options::Kind kind) {
    switch (kind) {
        case options::Kind::kGroup: return "group";
        case options::Kind::kSetting: return "setting";
        case options::Kind::kPort: return "port";
        case options::Kind::kButtonMapping: return "button mapping";
        case options::Kind::kRestartNow: return "restart now";
        case options::Kind::kRestartLater: return "restart later";
    }
    return "?";
}

}  // namespace

void Declare(const std::string& name, const std::string& value) {
    std::lock_guard<std::mutex> hold(Lock());
    Declared()[name] = value;
}

void LogIfAsked() {
    // PS2HOST_CONFORMANCE_DUMP=1 asks without any pc_settings.ini (runkit --clean: the port's true defaults)
    const char* env = std::getenv("PS2HOST_CONFORMANCE_DUMP");
    const bool asked = (env && env[0] == '1') || SettingOn("conformance_dump", false);
    if (!asked) return;
    std::map<std::string, std::string> declared;
    {
        std::lock_guard<std::mutex> hold(Lock());
        declared = Declared();
    }
    for (const auto& [name, value] : declared) {
        if (name.compare(0, 8, "default ") == 0)
            std::fprintf(stderr, "[conformance] default %s = %s\n", name.c_str() + 8, value.c_str());
        else
            std::fprintf(stderr, "[conformance] declare %s = %s\n", name.c_str(), value.c_str());
    }
    LogChoices();
    // The pages as the player meets them: the top page first, then each group's (RESTART NEEDED is not a page
    // of settings).
    const int pages[] = {options::kTop, options::kDisplay, options::kPost, options::kRate, options::kRender,
                         options::kEnhance, options::kOptionP, options::kLanguage};
    for (const int page : pages) {
        const char* name = page == options::kTop ? "TOP" : options::PageName(page);
        for (const options::Line& line : options::Lines(page)) {
            std::string values;
            for (const std::string& v : line.values) values += (values.empty() ? "" : ",") + v;
            std::fprintf(stderr, "[conformance] page %s | %s | %s | %s | %s\n", name, KindName(line.kind),
                         line.label.c_str(), line.value.c_str(), values.c_str());
        }
    }
    std::fprintf(stderr, "[conformance] end\n");
}

}  // namespace conformance
}  // namespace ps2host
