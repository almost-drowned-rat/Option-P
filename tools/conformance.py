#!/usr/bin/env python3
"""Check a port against the "all ports" rules (toolkit_rules.md rule 5): what it declared and how it starts.

Option C's method: drive the port once from a clean environment and read what it applied. A run from an empty
folder (tools/runkit.py boot --clean: NO pc_settings.ini; the environment PS2HOST_CONFORMANCE_DUMP=1) prints, as it ends, the port's declarations, every
engine setting line with its value and value lists, and the RECOMP OPTIONS pages (host/src/conformance.cpp). The
port's release files are read as they are (recomplauncher.json). Every rule gives one line:

    OK          as the rule says
    DEVIATION   not as the rule says - exit 1
    ACCEPTED    a deviation the port declared in game.json "conformance": {"accept": {"R33": "why"}}
    OPEN        the rule waits for a decision; reported, never a deviation
    NOT RUN     the input is missing (no dump, no launcher file)

    python engine/tools/conformance.py --game games/<g>              # run the dump (runkit boot), then check
    python engine/tools/conformance.py --game games/<g> --log FILE   # check an existing dump run's log
    python engine/tools/conformance.py --game games/<g> --static     # the release files only, no run

game.json "conformance" (optional): "accept" {rule id: reason}; "shader_notice" "on"/"off" (the default the
maintainer chooses; OPEN until set); "top_order" [page names] (the RECOMP OPTIONS top page's order; OPEN until set);
"frames" (the dump run's length, default 600).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, ENGINE)

from ps2decomp import game as game_config  # noqa: E402

sys.path.insert(0, HERE)
import release_files  # noqa: E402  (the toolkit's launcher settings table, ENGINE_SETTINGS)

ON_OFF = {"on", "off"}


# ---- the dump ----
class Dump:
    def __init__(self, lines):
        self.declared, self.defaults, self.choices, self.pages = {}, {}, {}, []
        self.log = lines
        self.complete = False
        for line in lines:
            if not line.startswith("[conformance] "):
                continue
            body = line[len("[conformance] "):].rstrip("\n")
            if body == "end":
                self.complete = True
            elif body.startswith("declare "):
                k, _, v = body[len("declare "):].partition(" = ")
                self.declared[k] = v
            elif body.startswith("default "):
                k, _, v = body[len("default "):].partition(" = ")
                self.defaults[k] = v
            elif body.startswith("choice "):
                parts = [p.strip() for p in body[len("choice "):].split("|")]
                label, page, now, values, game_values, default, shown = (parts + [""] * 7)[:7]
                self.choices[label] = {"page": page, "now": now, "values": values.split(",") if values else [],
                                       "game_values": game_values, "default": default.replace("default ", "", 1),
                                       "shown": shown != "hidden"}     # (an older dump without the field: shown)
            elif body.startswith("page "):
                parts = [p.strip() for p in body[len("page "):].split("|")]
                page, kind, label, value, values = (parts + [""] * 5)[:5]
                self.pages.append({"page": page, "kind": kind, "label": label, "value": value, "values": values})

    def page(self, name):
        return [p for p in self.pages if p["page"] == name]

    def has_line(self, label):
        return any(p["label"].upper() == label.upper() for p in self.pages)


def choice_values(dump, label):
    """A choice's values from its own line (the setting values, ','-separated in the dump)."""
    c = dump.choices.get(label)
    return c["values"] if c else None


# ---- the rules ----
# Each: (id, text, function(dump, static, cfg) -> (state, detail)). States: OK, DEVIATION, OPEN, NOT RUN.
def r1(d, s, cfg):
    c = d.choices.get("V-sync")
    if not c:
        return "DEVIATION", "no V-sync line"
    return ("OK", "on") if c["now"] == "on" else ("DEVIATION", "V-sync starts %s" % c["now"])


def r2(d, s, cfg):
    """Of the on/off options only V-SYNC (and SHADER NOTICE, as decided) start on; port defaults included."""
    allowed_on = {"V-sync"}
    notice = cfg.get("shader_notice")
    if notice in (None, "on"):
        allowed_on.add("Shader notice")
    wrong = [label for label, c in d.choices.items()
             if set(c["values"]) == ON_OFF and c["now"] == "on" and label not in allowed_on]
    wrong += ["port default %s=%s" % (k, v) for k, v in d.defaults.items() if v in ("on", "1", "true")]
    wrong += ["%s line %s" % (p["page"] or "TOP", p["label"]) for p in d.pages
              if p["kind"] == "port" and p["values"].upper() in ("ON,OFF", "OFF,ON") and p["value"].upper() == "ON"]
    return ("DEVIATION", "start on: " + ", ".join(wrong)) if wrong else ("OK", "only %s on" % ", ".join(sorted(allowed_on)))


def r3(d, s, cfg):
    c = d.choices.get("Texture filtering")
    if not c:
        return "DEVIATION", "no Texture filtering line"
    line = next((l for l in d.log if l.startswith("[gpu] texture filtering")), "")
    if c["now"] != "auto":
        return "DEVIATION", "starts %s, not auto" % c["now"]
    if line and "fast" not in line.lower():
        return "DEVIATION", "auto applied as: %s" % line.strip()
    return "OK", "auto" + (" -> " + line.strip() if line else " (no [gpu] line: run without --gpu?)")


def list_rule(label, want, default=None):
    def check(d, s, cfg):
        values = choice_values(d, label)
        if values is None:
            return "DEVIATION", "no %s line" % label
        if values != want:
            return "DEVIATION", "%s values %s, want %s" % (label, "|".join(values), "|".join(want))
        if default is not None and d.choices[label]["now"] != default:
            return "DEVIATION", "%s starts %s, want %s" % (label, d.choices[label]["now"], default)
        return "OK", "|".join(values) + (" (starts %s)" % default if default else "")
    return check


def r8(d, s, cfg):
    c = d.choices.get("Render resolution")
    if not c:
        return "DEVIATION", "no Render resolution line"
    return ("OK", "NATIVE") if c["now"].upper() == "NATIVE" else ("DEVIATION", "native shown as %r" % c["now"])


def r10(d, s, cfg):
    bad = [p["label"] for p in d.pages if "BLENDING" in p["label"].upper()] + \
          [k for k in d.choices if "blending" in k.lower()]
    launcher = s.get("launcher") or {}
    bad += ["launcher " + e.get("id", "?") for e in launcher.get("settings", []) if "blending" in json.dumps(e).lower()]
    return ("DEVIATION", "GPU BLENDING shown: " + ", ".join(bad)) if bad else ("OK", "ini only")


def r11(d, s, cfg):
    if d.has_line("FRAME PACING") or "Frame pacing" in d.choices:
        return "DEVIATION", "FRAME PACING has a menu line"
    if d.declared.get("frame pacing default") == "off":
        return "DEVIATION", "the port turned frame pacing's default off"
    return "OK", "no line, default auto"


def r13(d, s, cfg):
    c = d.choices.get("Core hints")
    return ("OK", "auto") if c and c["now"] == "auto" else ("DEVIATION", "core hints start %s" % (c or {}).get("now"))


def r14(d, s, cfg):
    values = choice_values(d, "Button icons")
    want = ["auto", "playstation", "xbox", "switch2"]
    if values is None:
        return "DEVIATION", "no Button icons line"
    return ("OK", "|".join(values)) if values == want else ("DEVIATION", "values %s" % "|".join(values))


def r17(d, s, cfg):
    page = [p["label"].upper() for p in d.page("OPTION-P")]
    want = ["BUTTON ICONS", "TEXTURE FILTERING", "SHADER COMPILE", "SHADER NOTICE", "CORE HINTS"]
    # BUTTON ICONS only where the port replaces the game's symbols (pc_menu.cpp Shown): hidden is no deviation
    icons_hidden = not d.choices.get("Button icons", {}).get("shown", True)
    if icons_hidden:
        want.remove("BUTTON ICONS")
    missing = [w for w in want if w not in page]
    if d.page("RENDERING"):
        return "DEVIATION", "a RENDERING page exists"
    note = " (BUTTON ICONS hidden: no symbols replaced yet)" if icons_hidden else ""
    return ("DEVIATION", "OPTION-P lacks " + ", ".join(missing)) if missing else ("OK", ", ".join(page) + note)


def r_top_order(d, s, cfg):
    top = [p["label"] for p in d.page("TOP")]
    order = cfg.get("top_order")
    if not order:
        return "OPEN", "no standard order decided; this port: " + " / ".join(top)
    seen = [t for t in top if t.upper() in [o.upper() for o in order]]
    return ("OK", " / ".join(top)) if [x.upper() for x in seen] == [o.upper() for o in order if o.upper() in
                                                                      [t.upper() for t in seen]] \
        else ("DEVIATION", "top page %s, want %s" % (" / ".join(top), " / ".join(order)))


def r19(d, s, cfg):
    bad = [p["label"] for p in d.pages if p["label"] and not re.fullmatch(r"[A-Z0-9 :+\-./'&()!?%]+", p["label"])]
    return ("DEVIATION", "not plain English capitals: " + ", ".join(bad)) if bad else ("OK", "%d lines" % len(d.pages))


def declared_rule(name, want_text, ok=lambda v: bool(v)):
    def check(d, s, cfg):
        v = d.declared.get(name)
        return ("OK", "%s = %s" % (name, v)) if v is not None and ok(v) else \
               ("DEVIATION", "the port did not declare %s (%s)" % (name, want_text))
    return check


def r17_empty(d, s, cfg):
    """Every group on the top page opens a page with lines (GoW 1 12-14: an empty LANGUAGE group)."""
    groups = [p["label"] for p in d.page("TOP") if p["kind"] == "group"]
    if not groups:
        return "NOT RUN", "no TOP page in the dump"
    empty = [g for g in groups if not d.page(g)]
    return ("DEVIATION", "empty group(s): " + ", ".join(empty)) if empty else ("OK", ", ".join(groups))


def r31(d, s, cfg):
    line = next((l.strip() for l in d.log if "RUMBLE" in l and "no rumble adapter" in l), "")
    return ("DEVIATION", line) if line else ("OK", "no 'no rumble adapter' line")


def r56(d, s, cfg):
    if s.get("launcher") is None:
        return "DEVIATION", "no port/release/recomplauncher.json"
    return "OK", "present"


def launcher_default(setting_id, key, want):
    def check(d, s, cfg):
        launcher = s.get("launcher")
        if launcher is None:
            return "NOT RUN", "no recomplauncher.json"
        entry = next((e for e in launcher.get("settings", []) if e.get("id") == setting_id), None)
        if entry is None:
            return "DEVIATION", "launcher has no %s" % setting_id
        have = entry.get("defaults", {}).get(key)
        return ("OK", "%s=%s" % (key, have)) if have == want else ("DEVIATION", "launcher %s=%s, want %s" % (key, have, want))
    return check


GS_MODES = {2: "NTSC", 3: "PAL", 0x1A: "VGA", 0x50: "480p", 0x51: "1080i", 0x52: "720p"}


def r_pal_video(d, s, cfg):
    """PAL pre-check (video mode): the mode the game asked SetGsCrt for under the port's region answer, and the
    rate the host runs it at - known before any statement about speed (ZOE PAL 2026-11-07)."""
    modes = [int(m.group(1), 16) for m in (re.search(r"kernel SetGsCrt \(0x02\) a0=0x[0-9A-Fa-f]+ a1=0x([0-9A-Fa-f]+)", l)
                                           for l in d.log) if m]
    rates = [l.strip()[len("[host] "):] for l in d.log if re.match(r"\[host\] \d+(\.\d+)? Hz\s*$", l)]
    if not modes:
        return "NOT RUN", "no SetGsCrt call in the dump run"
    mode = modes[-1]
    return "OK", "SetGsCrt mode 0x%X (%s)%s; host %s" % (mode, GS_MODES.get(mode, "?"),
                                                         " (%d calls)" % len(modes) if len(modes) > 1 else "",
                                                         rates[-1] if rates else "rate not logged")


def r_pal_language(d, s, cfg):
    """PAL pre-check (language): a game that reads the console's settings (GetOsdConfigParam) may take its language
    from there - the port's LANGUAGE line then sets the OSD language (SetLanguages); 02_design.md 7d."""
    # the run's call table ("75  GetOsdConfigParam  x4") counts every call; the [host] lines only the logged ones
    table = [int(m.group(1)) for m in (re.search(r"^\s*\d+\s+GetOsdConfigParam\s+x(\d+)", l) for l in d.log) if m]
    calls = table[-1] if table else sum(1 for l in d.log if "kernel GetOsdConfigParam" in l)
    if not calls:
        return "OK", "no GetOsdConfigParam: the language is the game's own choice"
    if d.declared.get("languages"):
        return "OK", "GetOsdConfigParam x%d; languages declared (%s)" % (calls, d.declared["languages"])
    return "DEVIATION", ("GetOsdConfigParam x%d: the game may take its language from the console - find its bits "
                         "(16-20 = language) and declare the disc's languages (SetLanguages)" % calls)


def r56_toolkit_lines(d, s, cfg):
    """The launcher's toolkit lines as the toolkit's table has them (release_files.ENGINE_SETTINGS): the same
    choices and defaults - only label and help may be the port's (C.15: launcher json vs engine defaults)."""
    launcher = s.get("launcher")
    if launcher is None:
        return "NOT RUN", "no recomplauncher.json"
    wrong, seen = [], []
    for entry in launcher.get("settings", []):
        base = release_files.ENGINE_SETTINGS.get(entry.get("id"))
        if base is None:
            continue
        seen.append(entry["id"])
        for key in ("choices", "defaults", "advanced"):
            if entry.get(key) != base.get(key):
                wrong.append("%s %s" % (entry["id"], key))
    if wrong:
        return "DEVIATION", "not as the toolkit's: " + ", ".join(wrong)
    return "OK", "%d toolkit lines as the table" % len(seen)


def r56_generated(d, s, cfg):
    """The release files as game.json's "release" block writes them (tools/release_files.py --check)."""
    if not s.get("release_block"):
        return "NOT RUN", "no game.json \"release\" block (files written by hand)"
    if "error" in s["release_block"]:
        return "DEVIATION", "release block: %s" % s["release_block"]["error"]
    folder = s["release_folder"]
    try:
        want = release_files.files(s["release_block"])
    except release_files.ReleaseError as e:
        return "DEVIATION", "release block: %s" % e
    stale = []
    for name, text in want.items():
        path = os.path.join(folder, name)
        have = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
        if not release_files._same(name, have, text):
            stale.append(name)
    return ("DEVIATION", "stale: %s (run tools/release_files.py)" % ", ".join(stale)) if stale else ("OK", "current")


def r7_launcher(d, s, cfg):
    launcher = s.get("launcher")
    if launcher is None:
        return "NOT RUN", "no recomplauncher.json"
    entry = next((e for e in launcher.get("settings", []) if e.get("id") == "display_mode"), None)
    labels = [c.get("label", "").lower() for c in (entry or {}).get("choices", [])]
    return ("OK", " / ".join(labels)) if labels == ["windowed", "borderless", "fullscreen"] else \
           ("DEVIATION", "launcher display modes %s" % " / ".join(labels))


RULES = [
    ("R1", "V-Sync on by default", r1, True),
    ("R1L", "V-Sync on in the launcher's defaults", launcher_default("vsync", "vsync", "on"), False),
    ("R2", "only V-SYNC on of the on/off options (port defaults included)", r2, True),
    ("R3", "TEXTURE FILTERING starts AUTO, applied as FAST", r3, True),
    ("R5", "ANTIALIASING off / FXAA / SMAA", list_rule("Antialiasing", ["off", "fxaa", "smaa"], "off"), True),
    ("R6", "SHARPENING off / low / medium / high / max", list_rule("Sharpening", ["off", "low", "medium", "high", "max"], "off"), True),
    ("R7", "DISPLAY MODE windowed / borderless / fullscreen, starts windowed",
     list_rule("Display mode", ["windowed", "borderless", "fullscreen"], "windowed"), True),
    ("R7L", "launcher display modes in the same order", r7_launcher, False),
    ("R8", "RENDER RESOLUTION at native says NATIVE", r8, True),
    ("R10", "GPU BLENDING in no menu and no launcher file", r10, True),
    ("R11", "FRAME PACING: no menu line, default auto", r11, True),
    ("R12", "SHADER COMPILE off / skip / wait / hybrid, starts hybrid",
     list_rule("Shader compile", ["off", "skip", "wait", "hybrid"], "hybrid"), True),
    ("R12N", "SHADER NOTICE default", lambda d, s, cfg: ("OPEN", "no decision; starts %s" %
                                                         d.choices.get("Shader notice", {}).get("now"))
     if not cfg.get("shader_notice") else
     (("OK", cfg["shader_notice"]) if d.choices.get("Shader notice", {}).get("now") == cfg["shader_notice"]
      else ("DEVIATION", "starts %s" % d.choices.get("Shader notice", {}).get("now"))), True),
    ("R13", "CORE HINTS starts AUTO", r13, True),
    ("R14", "BUTTON ICONS auto / playstation / xbox / nintendo", r14, True),
    ("R16", "RECOMP OPTIONS top page order", r_top_order, True),
    ("R17", "OPTION-P page holds the toolkit's own lines; no RENDERING page", r17, True),
    ("R17E", "every top-page group opens a page with lines", r17_empty, True),
    ("R19", "RECOMP OPTIONS lines in English capitals", r19, True),
    ("R22", "SELECT menu on", declared_rule("select menu", "EnableSelectMenu(true)", lambda v: v == "on"), True),
    ("R25", "FIELD OF VIEW declared supported or not", declared_rule("field of view", "SetFieldOfViewSupported"), True),
    ("R26", "LANGUAGE: the disc's languages declared", declared_rule("languages", "SetLanguages"), True),
    ("R27", "the game's surround reaches the OS (5.1)", declared_rule("surround source", "SetSurroundSource",
                                                                      lambda v: v == "yes"), True),
    ("R28", "a wide picture (the game's own widescreen)", declared_rule("widescreen", "SetWidescreen",
                                                                       lambda v: v == "yes"), True),
    ("R31", "rumble reaches the controller", r31, True),
    ("PV", "pre-check: the video mode the game chose, the host's rate", r_pal_video, True),
    ("PL", "pre-check: a console-language game declares its languages", r_pal_language, True),
    ("R32", "memory card rotation: the port's save limits", declared_rule("card limits", "mc2::SetCardLimits"), True),
    ("R33", "prompt symbols follow the player's device", declared_rule("prompt symbols", "prompts::MapCell / MapTexture / SetSymbolColours / SetSymbolBases"), True),
    ("R56", "recomplauncher.json in the release files", r56, False),
    ("R56T", "the launcher's toolkit lines as the toolkit's table", r56_toolkit_lines, False),
    ("R56G", "release files as game.json \"release\" writes them", r56_generated, False),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(ap)
    ap.add_argument("--log", help="check this dump run's log instead of running one")
    ap.add_argument("--static", action="store_true", help="the release files only")
    args = ap.parse_args(argv)
    game = game_config.from_args(args)
    with open(game.path("game.json"), encoding="utf-8") as handle:
        cfg = json.load(handle).get("conformance", {})
    accept = cfg.get("accept", {})

    static = {}
    launcher_path = game.path(os.path.join("port", "release", "recomplauncher.json"))
    if os.path.exists(launcher_path):
        with open(launcher_path, encoding="utf-8") as handle:
            static["launcher"] = json.load(handle)
    static["release_folder"] = game.path(os.path.join("port", "release"))
    static["release_block"] = None              # no block: the files are the port's own (R56G NOT RUN)
    with open(game.path("game.json"), encoding="utf-8") as handle:
        has_block = "release" in json.load(handle)
    if has_block:
        try:
            static["release_block"] = release_files.release_block(game)
        except release_files.ReleaseError as e:
            static["release_block"] = {"error": str(e)}

    dump = None
    if not args.static:
        log = args.log
        if not log:
            run = [sys.executable, os.path.join(HERE, "runkit.py"), "--game", game.directory, "boot", "conformance",
                   "--frames", str(cfg.get("frames", 600)), "--clean", "--every", "100000"]
            print("PS2HOST_CONFORMANCE_DUMP=1 " + " ".join(run))
            # --clean: no pc_settings.ini at all (the port's true defaults); the dump is asked for by environment
            subprocess.call(run, env=dict(os.environ, PS2HOST_CONFORMANCE_DUMP="1"))
            log = game.path(os.path.join(game.build, "runs", "conformance", "run.log"))
        with open(log, encoding="utf-8", errors="replace") as handle:
            dump = Dump(handle.readlines())
        if not dump.complete:
            print("no complete [conformance] dump in %s (a host without conformance.cpp, or the run did not end)"
                  % log)
            dump = None

    deviations = 0
    for rule_id, text, check, needs_dump in RULES:
        if needs_dump and dump is None:
            state, detail = "NOT RUN", "no dump"
        else:
            try:
                state, detail = check(dump or Dump([]), static, cfg)
            except Exception as error:  # a malformed dump line: the rule is not checked, said so
                state, detail = "NOT RUN", "check failed: %s" % error
        if state == "DEVIATION" and rule_id in accept:
            state, detail = "ACCEPTED", "%s (%s)" % (accept[rule_id], detail)
        deviations += state == "DEVIATION"
        print("%-4s %-10s %s: %s" % (rule_id, state, text, detail))
    print("%d deviation(s)" % deviations)
    return 1 if deviations else 0


if __name__ == "__main__":
    raise SystemExit(main())
