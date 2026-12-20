/*
 * The port's settings (settings.h): a map of keys to values, read from and
 * written to one text file. Lines are `key=value`; anything else (comments,
 * blank lines) is left out when the file is written again.
 */

#include "ps2host/conformance.h"
#include "ps2host/settings.h"

#include <atomic>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>

namespace ps2host {

namespace {

std::mutex g_lock;
std::atomic<std::uint64_t> g_generation{1};     // SettingsGeneration: moved under g_lock by every change
std::map<std::string, std::string> g_values;
std::map<std::string, std::string> g_session;     // SessionSetting: over g_values, never written
std::map<std::string, std::string> g_defaults;    // SetSettingDefault: under g_values, over a getter's fallback
std::string g_path;

std::string Trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

void Write() {
    if (g_path.empty()) return;
    std::ofstream out(g_path, std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[settings] cannot write %s\n", g_path.c_str());
        return;
    }
    out << "# The PC port's settings (PC SETTINGS in the main menu).\n";
    for (const auto& [key, value] : g_values) out << key << '=' << value << '\n';
}

}  // namespace

void LoadSettings(const std::string& path) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_path = path;
    g_values.clear();
    std::ifstream in(path);
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        // A UTF-8 byte order mark before the first line (a file saved so by an editor, or PowerShell's
        // Set-Content -Encoding utf8): not its key's - the first setting was lost to it (ps2-port-engine 90281dd).
        if (first && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
        first = false;
        const auto equals = line.find('=');
        if (line.empty() || line[0] == '#' || equals == std::string::npos) continue;
        const std::string key = Trim(line.substr(0, equals));
        if (!key.empty()) g_values[key] = Trim(line.substr(equals + 1));
    }
    g_generation.fetch_add(1, std::memory_order_release);
}

std::uint64_t SettingsGeneration() { return g_generation.load(std::memory_order_acquire); }

const std::string& SettingsPath() { return g_path; }

std::string Setting(const std::string& key, const std::string& fallback) {
    std::lock_guard<std::mutex> hold(g_lock);
    const auto session = g_session.find(key);
    if (session != g_session.end()) return session->second;
    const auto found = g_values.find(key);
    if (found != g_values.end()) return found->second;
    const auto port = g_defaults.find(key);
    return port == g_defaults.end() ? fallback : port->second;
}

void SetSettingDefault(const std::string& key, const std::string& value) {
    conformance::Declare("default " + key, value);
    std::lock_guard<std::mutex> hold(g_lock);
    g_defaults[key] = value;
    g_generation.fetch_add(1, std::memory_order_release);
}

std::string SettingDefault(const std::string& key, const std::string& fallback) {
    std::lock_guard<std::mutex> hold(g_lock);
    const auto port = g_defaults.find(key);
    return port == g_defaults.end() ? fallback : port->second;
}

bool SettingOn(const std::string& key, bool fallback) {
    const std::string value = Setting(key, fallback ? "on" : "off");
    return value == "on" || value == "1" || value == "true" || value == "yes";
}

void SetSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    if (g_values.count(key) && g_values[key] == value) return;
    g_values[key] = value;
    g_generation.fetch_add(1, std::memory_order_release);
    Write();
    // Each change in the log too (the maintainer 2026-11-20, issue 10: a report shows what was set when).
    if (key != "window_rect") std::fprintf(stderr, "[settings] %s=%s\n", key.c_str(), value.c_str());
}

void LogSettings() {
    std::lock_guard<std::mutex> hold(g_lock);
    std::fprintf(stderr, "[settings] %s:", g_path.empty() ? "(none)" : g_path.c_str());
    for (const auto& [key, value] : g_values)
        if (key != "window_rect") std::fprintf(stderr, " %s=%s", key.c_str(), value.c_str());
    std::fprintf(stderr, "\n");
}

void SetSettingOn(const std::string& key, bool on) { SetSetting(key, on ? "on" : "off"); }

void RunSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_values[key] = value;
    g_generation.fetch_add(1, std::memory_order_release);
}

// (ps2-port-engine PR #7, 568781e: a LAN game's host's settings taken for the game, the player's file as it is)
void SessionSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_session[key] = value;
    g_generation.fetch_add(1, std::memory_order_release);
}

void ClearSessionSettings() {
    std::lock_guard<std::mutex> hold(g_lock);
    g_session.clear();
    g_generation.fetch_add(1, std::memory_order_release);
}

}  // namespace ps2host
