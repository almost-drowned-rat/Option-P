/*
 * The port's own settings: the PC enhancements a player chooses (fullscreen,
 * ...), kept between runs in a small text file of `key=value` lines and
 * written whenever one changes. A game's hooks offer them in its own menus
 * (Burnout 3: port/overrides.cpp, "PC SETTINGS"); the host applies them.
 */

#ifndef PS2HOST_SETTINGS_H
#define PS2HOST_SETTINGS_H

#include <cstdint>
#include <string>

namespace ps2host {

/* Reads the settings from `path` (none yet is no error) and keeps it as the
   file later changes go to. */
void LoadSettings(const std::string& path);
/* Where they are kept ("" before LoadSettings). */
const std::string& SettingsPath();

/* A setting's value, or `fallback` when it has none. */
std::string Setting(const std::string& key, const std::string& fallback = "");
bool SettingOn(const std::string& key, bool fallback = false);
/* Sets one and writes the file. */
void SetSetting(const std::string& key, const std::string& value);
void SetSettingOn(const std::string& key, bool on);
/* A port's own default for one (God of War II's CUTSCENE ENHANCEMENT on, the maintainer 2026-12-12): what Setting
   gives while the file has no value - over the getter's fallback, never written. A port sets it before its first
   frame. SettingDefault: that default, else `fallback` (a menu's reset to the default, pc_menu's DefaultValue). */
void SetSettingDefault(const std::string& key, const std::string& value);
std::string SettingDefault(const std::string& key, const std::string& fallback);
/* Sets one for this run only (--setting): the file is not written. */
void RunSetting(const std::string& key, const std::string& value);
/* Sets one for a session (a LAN game's host's, say): read before the file's value, never written to the file,
   until ClearSessionSettings. */
void SessionSetting(const std::string& key, const std::string& value);
void ClearSessionSettings();
/* Counts every change of what Setting can give (a load, a set, a default, a session value): a value worked out
   from settings and wanted often - on a hot path - is kept and worked out again only when this has moved
   (window.cpp's SettingAspect: God of War II's UI filter asked it every PATH1 kick, its mutex and map lookups 2 %
   of the VIF1 worker in a fight - P1's sample 2026-12-13). */
std::uint64_t SettingsGeneration();
/* All of them in one log line ("[settings] <file>: key=value ..."), as a run starts; SetSetting logs each change. */
void LogSettings();

}  // namespace ps2host

#endif  /* PS2HOST_SETTINGS_H */
