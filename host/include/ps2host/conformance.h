/*
 * The "all ports" rules' run-time side (toolkit_rules.md rule 5; tools/conformance.py checks them).
 *
 * Every port-facing setter that declares a capability or changes a default notes it here (Declare); a run with the
 * setting conformance_dump=1 prints, as it ends, one line per declaration, the RECOMP OPTIONS pages as the player
 * would see them (every line with its value - from a clean folder: its default - and its value list) and every
 * default a port changed. Option C's method: drive the port once from a clean environment, read what it applied.
 *
 *   [conformance] declare <name> = <value>          (FIELD OF VIEW supported, card limits, widescreen, ...)
 *   [conformance] default <key> = <value>           (SetSettingDefault: a port's own default)
 *   [conformance] page <PAGE> | <kind> | <label> | <value> | <values a,b,c>
 *   [conformance] end
 */
#pragma once

#include <string>

namespace ps2host {
namespace conformance {

/* A capability or default a port declared (the last value of a name wins). Any thread. */
void Declare(const std::string& name, const std::string& value);

/* pc_menu.cpp: every engine setting line with its full value lists (setting values, the game menu's), its page
   and its value now ("[conformance] choice <label> | <page> | <value> | <a,b,c> | <A,B,C> | default <d>"). */
void LogChoices();

/* The dump (when conformance_dump=1, or the environment PS2HOST_CONFORMANCE_DUMP=1 - that one needs no
   pc_settings.ini, so the run shows the port's true defaults): from the end of a run. */
void LogIfAsked();

}  // namespace conformance
}  // namespace ps2host
