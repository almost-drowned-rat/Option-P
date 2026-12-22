#!/usr/bin/env python3
"""Name functions from evidence, and share those names between games.

    python engine/tools/signatures.py name               # write config/names.csv
    python engine/tools/signatures.py export             # add its names to the library
    python engine/tools/signatures.py compare --elf other.elf
    python engine/tools/signatures.py port-from --sibling ../gow2/games/gow2 --overrides ../gow2/games/gow2/port/overrides.cpp
    python engine/tools/signatures.py port-from --sibling ../gow2/games/gow2 --addresses 0x2D4D08 0x186A80

`name` collects every name the evidence supports (kernel stubs, the status table,
self-identifying diagnostic strings, the cross-game signature library) into the game's `config/names.csv`. `export`
adds the game's named functions to `engine/signatures/library.json`, so the next
game is named from them. `compare` measures how much code the game shares with
another executable, with no names involved. `port-from` finds a sibling game's addresses (its port's overrides, or a
list) in this game: the function by signature, else a masked window - unique, ambiguous or not found (toolkit rule 2;
God of War from God of War II did this by hand, P2's sigmatch.py).
"""

from __future__ import annotations

import argparse
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from ps2decomp import game as game_config
from ps2decomp import naming, signatures
from ps2decomp.elf import ElfFile

# Below this many instructions a match is too likely to be coincidence to name a
# function by: a leaf that returns a constant looks the same everywhere.
MIN_INSTRUCTIONS = 4


def _image(elf):
    section = elf.exec_sections[0]
    return elf.section_data(section), section.addr


def _names_path(game):
    return game.path(os.path.join(os.path.dirname(game.status), "names.csv"))


def name(game) -> int:
    database = game.load_database()
    image, base = _image(game.load_elf())
    sigs = signatures.compute(database, image, base)
    sizes = {f["addr"]: f["instructions"] for f in database["functions"]}
    library = signatures.Library.load()
    names = {}
    table = naming.syscall_table()
    for address, service in naming.syscall_stubs(database, image, base).items():
        if service in table:
            names[address] = (table[service], "kernel service %s0x%02X"
                              % ("-" if service < 0 else "", abs(service)))
    for address, text in naming.status_names(game.path(game.status)).items():
        names.setdefault(address, (text, "status table"))
    for address, (text, message) in naming.diagnostic_names(database).items():
        names.setdefault(address, (text, "diagnostic string"))
    for address, (text, evidence) in naming.rpc_names(database, image, base).items():
        names.setdefault(address, (text, "SIF RPC call sites - " + evidence))
    from_library = 0
    for address, key in sigs.items():
        if address in names or sizes.get(address, 0) < MIN_INSTRUCTIONS:
            continue
        found = library.name_for(key)
        if found:
            seen = ";".join(library.sources(key))
            names[address] = (found, "signature library (%s)" % seen)
            from_library += 1
    path = _names_path(game)
    naming.save(path, names)
    sources = collections.Counter(source.split(" (")[0].split(" - ")[0].split(" 0x")[0].split(" -0x")[0]
                                  for _n, source in names.values())
    print("named %d functions -> %s" % (len(names), path))
    for source, count in sources.most_common():
        print("  %-24s %d" % (source, count))
    return 0


def export(game) -> int:
    database = game.load_database()
    image, base = _image(game.load_elf())
    sigs = signatures.compute(database, image, base)
    sizes = {f["addr"]: f["instructions"] for f in database["functions"]}
    library = signatures.Library.load()
    before = len(library.entries)
    library.withdraw(game.executable)
    added = 0
    for address, (text, _source) in naming.load(_names_path(game)).items():
        if address in sigs and sizes.get(address, 0) >= MIN_INSTRUCTIONS:
            library.add(sigs[address], text, game.executable)
            added += 1
    library.save()
    ambiguous = sum(1 for entry in library.entries.values() if len(entry) > 1)
    print("exported %d names; library has %d signatures (%+d, %d ambiguous)"
          % (added, len(library.entries), len(library.entries) - before, ambiguous))
    return 0


def compare(game, other_path: str, show: int) -> int:
    import analyze

    database = game.load_database()
    image, base = _image(game.load_elf())
    other_db = analyze.build_database(other_path, verbose=False)
    other_image, other_base = _image(ElfFile.load(other_path))
    ours = signatures.compute(database, image, base)
    theirs = collections.Counter(signatures.compute(other_db, other_image, other_base).values())
    functions = {f["addr"]: f for f in database["functions"]}
    names = naming.load(_names_path(game))

    eligible = [a for a in ours if functions[a]["instructions"] >= MIN_INSTRUCTIONS]
    shared = [a for a in eligible if theirs[ours[a]]]
    total_bytes = sum(functions[a]["size"] for a in eligible)
    shared_bytes = sum(functions[a]["size"] for a in shared)
    print("%s against %s" % (game.executable, os.path.basename(other_path)))
    print("  functions of %d+ instructions : %d" % (MIN_INSTRUCTIONS, len(eligible)))
    print("  ...also present in the other : %d (%.1f%%), %s bytes (%.1f%%)"
          % (len(shared), 100.0 * len(shared) / max(1, len(eligible)),
             format(shared_bytes, ","), 100.0 * shared_bytes / max(1, total_bytes)))
    named = [a for a in shared if a in names]
    print("  ...of which already named    : %d" % len(named))
    if show:
        print("  largest shared functions:")
        for address in sorted(shared, key=lambda a: -functions[a]["size"])[:show]:
            label = names.get(address, ("", ""))[0] or functions[address].get("string_hint", "")
            print("    0x%08X %6d bytes  %s" % (address, functions[address]["size"], label[:60]))
    return 0


def override_addresses(path: str) -> list:
    """[(address, what)] of every ps2host::Override / OverrideInOverlay registration in a port's source."""
    import re

    # The function argument may be a template with commas of its own (Mc2Logged<ps2host::mc2::GetInfo, 0x02>).
    pattern = re.compile(r'Override(?:InOverlay)?\(\s*(?:"[^"]*",\s*)?0x([0-9A-Fa-f]+)u?\s*,\s*'
                         r'(?:[^,<"]|<[^>]*>)+,\s*"([^"]*)"')
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [(int(m.group(1), 16), m.group(2)) for m in pattern.finditer(handle.read())]


def port_from(game, sibling_dir: str, addresses: list, window: int) -> int:
    # The sibling first: loading a game configures the engine's memory layout, and ours must be the one left.
    sibling = game_config.load(sibling_dir)
    theirs = (sibling.load_database(),) + _image(sibling.load_elf())
    game = game_config.load(game.directory)
    ours = (game.load_database(),) + _image(game.load_elf())
    what = dict(addresses)
    results = signatures.match_addresses(theirs, ours, [a for a, _ in addresses], window)
    deltas = collections.Counter()
    counts = collections.Counter()
    print("%s's addresses in %s (window %d words)" % (sibling.executable, game.executable, window))
    for address, kind, hits in results:
        if not hits:
            state = "NOT FOUND" + (" (in no function: data? find it from the code using it)"
                                   if kind == "loose window" else "")
            counts["not found"] += 1
        elif len(hits) == 1:
            state = "0x%08X" % hits[0]
            deltas[hits[0] - address] += 1
            counts["unique"] += 1
        else:
            state = "AMBIGUOUS %d: %s" % (len(hits), " ".join("0x%08X" % h for h in hits[:6]))
            counts["ambiguous"] += 1
        print("  0x%08X %-16s -> %-44s %s" % (address, kind, state, what.get(address, "")[:56]))
    print("  %s" % ", ".join("%s %d" % kv for kv in sorted(counts.items())))
    if deltas:
        print("  most common moves (ours - theirs): %s" % ", ".join(
            "%s0x%X x%d" % ("-" if d < 0 else "+", abs(d), n) for d, n in deltas.most_common(4)))
    return 0 if not counts["not found"] and not counts["ambiguous"] else 3


def hot_paths(game) -> int:
    """Which known hot paths (signatures/hot_paths.json) this game has, and where (toolkit rule 6)."""
    entries = signatures.load_hot_paths()
    if not entries:
        print("hot-paths: %s holds none yet" % signatures.HOT_PATHS_PATH)
        return 0
    ours = (game.load_database(),) + _image(game.load_elf())
    print("%s: the known hot paths (%s)" % (game.executable, os.path.basename(signatures.HOT_PATHS_PATH)))
    found = 0
    for entry, kind, hits in signatures.find_known(ours, entries):
        if hits and len(hits) == entry.get("copies", 1):
            state, found = " ".join("0x%08X" % h for h in hits), found + 1
        elif hits:
            state = "AMBIGUOUS %d: %s" % (len(hits), " ".join("0x%08X" % h for h in hits[:4]))
        else:
            state = "-"
        print("  %-28s %-9s %-24s %s" % (entry["name"][:28], kind, state, entry.get("helper", "")))
        if hits and entry.get("note"):
            print("  %28s %s" % ("", entry["note"]))
    print("  %d of %d found (each as often as it should be); register each with its helper in the port"
          % (found, len(entries)))
    return 0


def hot_paths_add(game, address: int, name_: str, helper: str, note: str, copies: int = 1) -> int:
    """Records this game's form of a hot path (its signature and masked window) under `name_`."""
    ours = (game.load_database(),) + _image(game.load_elf())
    form = dict(signatures.form_of(ours, address), source="%s 0x%08X" % (game.executable, address))
    entries = signatures.load_hot_paths()
    entry = next((e for e in entries if e["name"] == name_), None)
    if entry is None:
        entry = {"name": name_, "forms": []}
        entries.append(entry)
    if helper:
        entry["helper"] = helper
    if note:
        entry["note"] = note
    if copies != 1:
        entry["copies"] = copies              # the same code more than once (God of War's two movie-blank handlers)
    entry["forms"] = [f for f in entry["forms"] if not f["source"].startswith(game.executable + " ")] + [form]
    signatures.save_hot_paths(entries)
    print("hot-paths: %s - %s (%s)" % (name_, form["source"], "signature + window" if "signature" in form
                                       else "window"))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("command", choices=("name", "export", "compare", "port-from", "hot-paths", "hot-paths-add"))
    parser.add_argument("--address", help="hot-paths-add: this game's address of the hot path (hex)")
    parser.add_argument("--name", dest="hot_name", help="hot-paths-add: the hot path's name (one entry per name)")
    parser.add_argument("--helper", default="", help="hot-paths-add: the toolkit helper or port function it uses")
    parser.add_argument("--note", default="", help="hot-paths-add: what a port must give it (flag, counter...)")
    parser.add_argument("--copies", type=int, default=1, help="hot-paths-add: how often the game has this code")
    parser.add_argument("--elf", help="the other executable, for compare")
    parser.add_argument("--show", type=int, default=15)
    parser.add_argument("--sibling", help="port-from: the sibling game's directory (game.json, its analysis)")
    parser.add_argument("--overrides", help="port-from: the sibling port's source whose Override addresses to find")
    parser.add_argument("--addresses", nargs="*", default=[], help="port-from: sibling addresses (hex) to find")
    parser.add_argument("--window", type=int, default=12, help="port-from: masked words compared in a window")
    args = parser.parse_args(argv)
    game = game_config.from_args(args)
    if args.command == "name":
        return name(game)
    if args.command == "export":
        return export(game)
    if args.command == "hot-paths":
        return hot_paths(game)
    if args.command == "hot-paths-add":
        if not args.address or not args.hot_name:
            parser.error("hot-paths-add needs --address and --name")
        return hot_paths_add(game, int(args.address, 16), args.hot_name, args.helper, args.note, args.copies)
    if args.command == "port-from":
        if not args.sibling or not (args.overrides or args.addresses):
            parser.error("port-from needs --sibling and --overrides and/or --addresses")
        found = override_addresses(args.overrides) if args.overrides else []
        found += [(int(a, 16), "") for a in args.addresses]
        return port_from(game, args.sibling, found, max(signatures.MIN_WINDOW, args.window))
    if not args.elf:
        parser.error("compare needs --elf")
    return compare(game, args.elf, args.show)


if __name__ == "__main__":
    raise SystemExit(main())
