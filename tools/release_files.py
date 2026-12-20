#!/usr/bin/env python3
"""A port's release files from game.json's "release" block: port/release/linux.sh, recomplauncher.json, README.txt.

Every port wrote these by hand (consolidation Z26, toolkit_rules.md rules 5 and 6): the Linux release's variables,
RecompLauncher's manifest whose settings block repeats the toolkit's own settings word for word, and the README.
Here the toolkit's settings come from ONE table (ENGINE_SETTINGS below) - a change there (a setting removed from the
launcher, as GPU BLENDING 2026-12-08; a default, as V-Sync on) reaches every port at its next generation - and the
port's block holds only what is its own.

    python engine/tools/release_files.py --game games/<g>            # write the three files
    python engine/tools/release_files.py --game games/<g> --check    # exit 1 if the files differ (release scripts)
    python engine/tools/release_files.py --game games/<g> --print F  # one file to stdout (linux.sh, recomplauncher.json, README.txt)

game.json "release" (keys; * = required):
    *name           "God of War II Recompiled" (the manifest's name)
    *repo           "owner/repository"
    *short          "gow2": the game's executable (data/gow2) and the launcher's (gow2_launcher[.exe])
    *appimage       "GoW2-x86_64.AppImage"
    *inputs         the manifest's inputs, as RecompLauncher takes them (the disc, its check, extra discs)
     prepare_args   the launcher's arguments for the first start (default: --image={input:game} --go --no-start)
    *linux          {"game", "disc", "title", "desktop_name", "desktop_comment"} + any other LAUNCHER_* variable
                    of tools/linux/release_linux.sh as {"extra_disc": ...} -> LAUNCHER_EXTRA_DISC
     settings       the launcher's lines in order: a toolkit setting by id ("vsync"), a toolkit setting with its own
                    words ({"id": "aspect", "help": "..."}), or the port's own line (a whole entry, with "choices")
                    (default: DEFAULT_SETTINGS)
     disc_id        the disc's executable for the README (default: game.json "executable")
     known_issues   ["...", ...] the README's known issues
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, ENGINE)

from ps2decomp import game as game_config  # noqa: E402


def _choices(key, pairs):
    return [{"label": label, "set": {key: value}} for label, value in pairs]


def _on_off(key, first_on=False):
    pairs = [("On", "on"), ("Off", "off")] if first_on else [("Off", "off"), ("On", "on")]
    return _choices(key, pairs)


# The toolkit's settings as RecompLauncher shows them (the words: God of War II v0.5.2, field of view and stretch
# cutscenes ZOE v0.8.9). Defaults by the rules: only V-Sync on (2026-12-08/12-13), texture filtering auto
# (2026-12-13), display mode windowed (2026-12-13). GPU BLENDING never (ini only, 2026-12-08).
ENGINE_SETTINGS = {
    "display_mode": {
        "id": "display_mode", "label": "Display mode",
        "help": "Windowed remembers its size and place, borderless lets you switch apps quickly, fullscreen gives the "
                "game the screen to itself. Alt+Enter switches in the game.",
        "choices": [
            {"label": "Windowed", "set": {"fullscreen": "off"}},
            {"label": "Borderless", "set": {"fullscreen": "on", "fullscreen_mode": "borderless"}},
            {"label": "Fullscreen", "set": {"fullscreen": "on", "fullscreen_mode": "fullscreen"}},
        ],
        "defaults": {"fullscreen": "off"},
    },
    "aspect": {
        "id": "aspect", "label": "Aspect ratio",
        "help": "A wider picture: you see more of the world at the sides, nothing is stretched. 4:3 is the original.",
        "choices": _choices("aspect", [(a, a) for a in ("4:3", "16:9", "16:10", "21:9", "32:9")]),
        "defaults": {"aspect": "4:3"},
    },
    "stretch_cutscenes": {
        "id": "stretch_cutscenes", "label": "Stretch cutscenes",
        "help": "With a wide aspect ratio: movies fill the picture (stretched) instead of 4:3 between bars.",
        "choices": _on_off("stretch_cutscenes"),
        "defaults": {"stretch_cutscenes": "off"},
    },
    "field_of_view": {
        "id": "field_of_view", "label": "Field of view",
        "help": "How much of the world the camera takes in.",
        "choices": _choices("field_of_view", [("Original", "0")] + [("+%d" % d, str(d)) for d in (5, 10, 15, 20, 25, 30)]),
        "defaults": {"field_of_view": "0"},
    },
    "vsync": {
        "id": "vsync", "label": "V-sync",
        "help": "Waits for the screen's refresh: no tearing.",
        "choices": _on_off("vsync", first_on=True),
        "defaults": {"vsync": "on"},
    },
    "antialiasing": {
        "id": "antialiasing", "label": "Antialiasing",
        "help": "Smoother edges.",
        "choices": _choices("antialiasing", [("Off", "off"), ("FXAA", "fxaa"), ("SMAA", "smaa")]),
        "defaults": {"antialiasing": "off"},
    },
    "anisotropic": {
        "id": "anisotropic", "label": "Anisotropic filter",
        "help": "Textures seen at a flat angle stay sharp.",
        "choices": _choices("anisotropic", [("Off", "off")] + [("%dx" % n, str(n)) for n in (2, 4, 8, 16)]),
        "defaults": {"anisotropic": "off"},
    },
    "upscaling": {
        "id": "upscaling", "label": "Upscaling",
        "help": "A picture drawn smaller than the window: filtered up, or AMD FSR 1 (sharper edges).",
        "choices": _choices("upscaling", [("Bilinear", "linear"), ("FSR", "fsr1")]),
        "defaults": {"upscaling": "linear"},
    },
    "sharpening": {
        "id": "sharpening", "label": "Sharpening",
        "help": "Sharper textures and details, with Bilinear or FSR.",
        "choices": _choices("sharpening", [(v.capitalize(), v) for v in ("off", "low", "medium", "high", "max")]),
        "defaults": {"sharpening": "off"},
    },
    "texture_filtering": {
        "id": "texture_filtering", "label": "Texture filtering", "advanced": True,
        "help": "Accurate filters textures exactly as the PS2, Fast by the graphics card (quicker, for weak graphics "
                "cards), Auto picks.",
        "choices": _choices("texture_filtering", [("Auto", "auto"), ("Accurate", "accurate"), ("Fast", "fast")]),
        "defaults": {"texture_filtering": "auto"},
    },
}
# A port that declares no wide picture and no field of view: the lines every port has.
DEFAULT_SETTINGS = ["display_mode", "vsync", "antialiasing", "anisotropic", "upscaling", "sharpening",
                    "texture_filtering"]

LINUX_VARS = {"game": "LAUNCHER_GAME", "disc": "LAUNCHER_DISC", "title": "LAUNCHER_TITLE",
              "desktop_name": "DESKTOP_NAME", "desktop_comment": "DESKTOP_COMMENT"}


class ReleaseError(Exception):
    pass


def release_block(game) -> dict:
    with open(game.path("game.json"), encoding="utf-8") as handle:
        data = json.load(handle)
    block = data.get("release")
    if not isinstance(block, dict):
        raise ReleaseError("game.json has no \"release\" block (see tools/release_files.py's head)")
    missing = [k for k in ("name", "repo", "short", "appimage", "inputs", "linux") if k not in block]
    if missing:
        raise ReleaseError("game.json \"release\" lacks: " + ", ".join(missing))
    block = dict(block)
    block.setdefault("disc_id", data.get("executable", ""))
    block.setdefault("title", data.get("title") or data.get("name", ""))
    return block


def settings_entries(block: dict) -> list:
    out = []
    for item in block.get("settings", DEFAULT_SETTINGS):
        if isinstance(item, str):
            if item not in ENGINE_SETTINGS:
                raise ReleaseError("release.settings: %r is no toolkit setting (%s)" % (item, ", ".join(ENGINE_SETTINGS)))
            out.append(json.loads(json.dumps(ENGINE_SETTINGS[item])))
        elif isinstance(item, dict) and "choices" in item:
            if item.get("id") in ENGINE_SETTINGS:
                raise ReleaseError("release.settings: %r is the toolkit's - give its id (and only its words)" % item["id"])
            out.append(item)
        elif isinstance(item, dict) and item.get("id") in ENGINE_SETTINGS:
            entry = json.loads(json.dumps(ENGINE_SETTINGS[item["id"]]))
            unknown = set(item) - {"id", "label", "help"}
            if unknown:
                raise ReleaseError("release.settings %s: only label and help may be the port's (%s)"
                                   % (item["id"], ", ".join(sorted(unknown))))
            entry.update({k: v for k, v in item.items() if k != "id"})
            out.append(entry)
        else:
            raise ReleaseError("release.settings: %r is neither a toolkit id nor a whole entry" % (item,))
    ids = [e["id"] for e in out]
    if len(ids) != len(set(ids)):
        raise ReleaseError("release.settings: an id twice")
    if any("blending" in json.dumps(e).lower() for e in out):
        raise ReleaseError("release.settings: GPU BLENDING is ini only (the maintainer 2026-12-08)")
    return out


def manifest(block: dict) -> dict:
    short = block["short"]
    programs = [short + "_launcher.exe", block["appimage"], short + "_launcher"]
    return {
        "$schema": "https://recomplauncher.com/schema/recomplauncher.json",
        "format": 1,
        "name": block["name"],
        "repo": block["repo"],
        "inputs": block["inputs"],
        "prepare": {
            "program": programs,
            "args": block.get("prepare_args", ["--image={input:game}", "--go", "--no-start"]),
            "env": {"RECOMP_NO_DIALOGS": "1"},
            "label": "Unpacking your disc, translating and compiling the game for your PC (a few minutes, only once)",
            "keeps_copy": True,
            "done": ["{install}/data/build/stamp.txt", "{install}/game/disc/disc.idx"],
        },
        "start": {"program": programs},
        "config": [{"id": "main", "format": "ini", "file": [{"path": "{install}/pc_settings.ini"}]}],
        "folders": {"saves": [{"path": "{install}/memcard"}], "logs": [{"path": "{install}/data/logs"}]},
        "saves": ["{install}/memcard"],
        "system": {
            "windows": {"version": "10", "graphics": {"vulkan": "1.3"}},
            "linux": {"glibc": "2.35", "graphics": {"vulkan": "1.3"}},
        },
        "settings": settings_entries(block),
        "actions": [
            {"id": "saves", "label": "Memory card", "help": "The game's saves.", "open": "saves"},
            {"id": "logs", "label": "Logs", "help": "What the last runs did (useful in a bug report).", "open": "logs"},
        ],
    }


def _shell_quote(value: str) -> str:
    return '"%s"' % str(value).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")


def linux_vars(block: dict) -> dict:
    linux = block["linux"]
    missing = [k for k in LINUX_VARS if k not in linux]
    if missing:
        raise ReleaseError("release.linux lacks: " + ", ".join(missing))
    out = {"LAUNCHER_GAME": linux["game"], "LAUNCHER_DISC": linux["disc"], "LAUNCHER_TITLE": linux["title"],
           "APPIMAGE_NAME": block["appimage"], "LAUNCHER_GAME_EXE": block["short"],
           "LAUNCHER_TAR_EXE": block["short"] + "_launcher", "DESKTOP_NAME": linux["desktop_name"],
           "DESKTOP_COMMENT": linux["desktop_comment"]}
    for key, value in linux.items():
        if key not in LINUX_VARS:
            out["LAUNCHER_" + key.upper()] = value
    return out


def linux_sh(block: dict) -> str:
    lines = ["# The Linux release's settings (engine/tools/linux/release_linux.sh reads them): the launcher's names and",
             "# the AppImage's. Written by engine/tools/release_files.py from game.json \"release\" - change it there.",
             "# The layout (the maintainer's rule 2026-11-21): only the launcher on top - the AppImage, or the tar.gz's",
             "# <short>_launcher - and the game built as data/<short>."]
    lines += ["%s=%s" % (k, _shell_quote(v)) for k, v in linux_vars(block).items()]
    return "\n".join(lines) + "\n"


def readme(block: dict) -> str:
    template = os.path.join(ENGINE, "templates", "game", "port", "release", "README.txt")
    with open(template, encoding="utf-8") as handle:
        text = handle.read()
    text = text.replace("@TITLE@", block["title"]).replace("@EXECUTABLE@", block["disc_id"])
    issues = block.get("known_issues") or []
    text = text.replace("(The game's own - fill in.)",
                        "\n".join("* " + i for i in issues) if issues else "None known yet.")
    return text


def files(block: dict) -> dict:
    return {"linux.sh": linux_sh(block),
            "recomplauncher.json": json.dumps(manifest(block), indent=2, ensure_ascii=False) + "\n",
            "README.txt": readme(block)}


def _same(name: str, have: str, want: str) -> bool:
    if name == "recomplauncher.json":           # the content, not the layout
        try:
            return json.loads(have) == json.loads(want)
        except ValueError:
            return False
    if name == "linux.sh":                      # the variables, not the comments
        def values(text):
            return [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
        return values(have) == values(want)
    return have.replace("\r\n", "\n") == want


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(ap)
    ap.add_argument("--check", action="store_true", help="exit 1 when a file differs from game.json's block")
    ap.add_argument("--print", dest="print_file", help="one file to stdout")
    args = ap.parse_args(argv)
    game = game_config.from_args(args)
    try:
        block = release_block(game)
        out = files(block)
    except ReleaseError as e:
        print("release_files: %s" % e, file=sys.stderr)
        return 2
    if args.print_file:
        sys.stdout.write(out[args.print_file])
        return 0
    folder = game.path(os.path.join("port", "release"))
    if args.check:
        differ = []
        for name, text in out.items():
            path = os.path.join(folder, name)
            have = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
            if not _same(name, have, text):
                differ.append(name)
        for name in out:
            print("%-20s %s" % (name, "DIFFERS (run tools/release_files.py)" if name in differ else "OK"))
        return 1 if differ else 0
    os.makedirs(folder, exist_ok=True)
    for name, text in out.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print("wrote %s" % os.path.join(folder, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
