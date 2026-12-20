"""Function signatures that survive relinking, for recognising code across games.

Games built against the same SDK or middleware contain the same library code: the
EE kernel stubs, Sony's libraries, the C runtime, RenderWare. Linked into a
different executable, that code keeps its instructions but not its addresses. Call
targets, the halves of absolute addresses and $gp-relative offsets all change,
while the rest stays the same.

A signature is a hash of the function's words with exactly those fields masked:

* `j`/`jal` targets (26 bits);
* `lui` immediates, the high half of an absolute address;
* the immediate of an instruction whose base register still holds a `lui` result,
  the low half of the same address;
* the immediate of an instruction based on $gp (small data).

Branch offsets are relative and stay in. Masking depends only on the instruction
stream and never on the values masked, so the same code always masks the same way.
The register tracking is a linear scan with no control flow, which is enough for
determinism.

Short functions collide: every `jr $ra; nop` looks alike. So the instruction count
is part of the signature, and a library entry carrying more than one name is never
used to name anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct

# Opcodes whose 16-bit immediate is added to the rs register: arithmetic and
# logical immediates, then every load and store form.
_BASED = ({0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x18, 0x19, 0x1A, 0x1B, 0x1E, 0x1F}
          | set(range(0x20, 0x30)) | {0x31, 0x33, 0x36, 0x37, 0x39, 0x3E, 0x3F})
_STORES = set(range(0x28, 0x30)) | {0x1F, 0x39, 0x3E, 0x3F}
_COP_STORES_AND_LOADS = {0x31, 0x33, 0x36, 0x39, 0x3E}   # write no general register
_GP = 28
_IMM = 0xFFFF
_TARGET = 0x03FFFFFF


def written_register(word: int):
    """The general register an instruction writes, as far as tracking needs it."""
    op = word >> 26
    rt = (word >> 16) & 31
    rd = (word >> 11) & 31
    if op == 3:                                   # jal
        return 31
    if op in (0x00, 0x1C):                        # SPECIAL, MMI
        return rd or None
    if op == 0x11 and ((word >> 21) & 31) in (0, 1, 2):   # mfc1, dmfc1, cfc1
        return rt
    if op == 0x12 and ((word >> 21) & 31) in (1, 2):      # qmfc2, cfc2
        return rt
    if op in _BASED and op not in _STORES and op not in _COP_STORES_AND_LOADS:
        return rt
    if op == 0x0F:
        return rt
    return None


def masked_words(words) -> list:
    """The words with every relocation-dependent field cleared."""
    high = set()                 # registers holding a lui result
    out = []
    for word in words:
        op = word >> 26
        rs = (word >> 21) & 31
        if op in (2, 3):
            word &= ~_TARGET
        elif op == 0x0F:
            word &= ~_IMM
        elif op in _BASED and (rs in high or rs == _GP):
            word &= ~_IMM
        out.append(word)
        written = written_register(word)
        if op == 0x0F:
            high.add(written)
        elif written is not None:
            high.discard(written)
    return out


def function_words(image: bytes, base: int, start: int, end: int) -> list:
    count = (end - start) // 4
    return list(struct.unpack_from("<%dI" % count, image, start - base))


def signature(image: bytes, base: int, start: int, end: int) -> str:
    words = masked_words(function_words(image, base, start, end))
    digest = hashlib.sha1(struct.pack("<%dI" % len(words), *words)).hexdigest()
    return "%d:%s" % (len(words), digest[:16])


def compute(database: dict, image: bytes, base: int) -> dict:
    """{function address: signature} for every function with a body."""
    return {func["addr"]: signature(image, base, func["addr"], func["end"])
            for func in database["functions"] if func["end"] > func["addr"]}


# A window's least length: shorter ones match by chance (every epilogue looks alike).
MIN_WINDOW = 6


class Code:
    """A game's code indexed for matching: functions by signature, each function's masked words, and the whole
    executable masked as one stream (code in no function of the analysis). Each made at its first use."""

    def __init__(self, program):
        self.database, self.image, self.base = program
        self._by_signature = None
        self._masked = None
        self._stream = None
        self._hashed = {}                      # {window length: ({hash: starts} in functions, {...} in the stream)}

    def masked(self) -> dict:
        if self._masked is None:
            self._masked = {f["addr"]: masked_words(function_words(self.image, self.base, f["addr"], f["end"]))
                            for f in self.database["functions"] if f["end"] > f["addr"]}
        return self._masked

    def stream(self) -> list:
        if self._stream is None:
            self._stream = masked_words(function_words(self.image, self.base, self.base,
                                                       self.base + 4 * (len(self.image) // 4)))
        return self._stream

    def by_signature(self, sig: str) -> list:
        if self._by_signature is None:
            self._by_signature = {}
            for address, s in compute(self.database, self.image, self.base).items():
                self._by_signature.setdefault(s, []).append(address)
        return sorted(self._by_signature.get(sig, []))

    def find(self, pattern: list, back: int = 0, stream: bool = False) -> list:
        """Where the masked `pattern` is in a function (each masked from its start); with `stream`, when it is in
        none, in the whole executable masked as one. The hit is the pattern's start + `back` words."""
        n = len(pattern)
        hits = [start + 4 * (k + back) for start, words in self.masked().items()
                for k in range(len(words) - n + 1) if words[k] == pattern[0] and words[k:k + n] == pattern]
        if not hits and stream:
            words = self.stream()
            hits = [self.base + 4 * (k + back) for k in range(len(words) - n + 1)
                    if words[k] == pattern[0] and words[k:k + n] == pattern]
        return sorted(hits)

    def find_hashed(self, key: str, back: int = 0, stream: bool = False) -> list:
        """As find, for a window kept only as its hash (window_hash: "count:sha1"), as the toolkit's lists keep
        them - no game's code words in the toolkit. Every window of that length is hashed once."""
        n = int(key.split(":")[0])
        in_functions, in_stream = self._hashed.setdefault(n, ({}, {}))
        if not in_functions:
            for start, words in self.masked().items():
                for k in range(len(words) - n + 1):
                    in_functions.setdefault(window_hash(words[k:k + n]), []).append(start + 4 * k)
        hits = [a + 4 * back for a in in_functions.get(key, [])]
        if not hits and stream:
            if not in_stream:
                words = self.stream()
                for k in range(len(words) - n + 1):
                    in_stream.setdefault(window_hash(words[k:k + n]), []).append(self.base + 4 * k)
            hits = [a + 4 * back for a in in_stream.get(key, [])]
        return sorted(hits)


def window_hash(words) -> str:
    """A masked window as the toolkit keeps it: its length and a hash, no code words."""
    return "%d:%s" % (len(words), hashlib.sha1(struct.pack("<%dI" % len(words), *words)).hexdigest()[:16])


def match_addresses(theirs, ours, addresses, window: int = 12) -> list:
    """Where a sibling game's code addresses are in this game (rule 1.1: a port from a sibling game).

    `theirs` / `ours`: (database, image, base). For each address in the sibling: the function it starts, matched
    by signature, or else a window of `window` masked words from the address (within its function), searched in
    every function of ours - so a loop head or a call site in the middle of a function is found too. Masking is
    per function from its start, the same in both games. An address in no function of the sibling's analysis (code
    reached only by a jump, or data) gets a window masked from the address itself.
    Code present several times in both (the same function k times - three Timer 2 stores, two movie-blank handlers)
    is taken by rank when both games have it the same number of times: the sibling's n-th copy is our n-th.
    Returns [(address, kind, hits)], kind one of "function" (whole-function signature), "function by rank",
    "window", "window by rank", "loose window" (no function of the sibling holds the address); hits the matching
    addresses of ours: one = unique, several = ambiguous, none = not found (for a loose window: data, or code the
    analysis did not see in this game either)."""
    import bisect

    their_db, their_image, their_base = theirs
    our = Code(ours)
    their_funcs = sorted((f["addr"], f["end"]) for f in their_db["functions"] if f["end"] > f["addr"])
    starts = [s for s, _ in their_funcs]
    their_by_signature = {}
    their_sigs = None                          # {function: signature} of the sibling, made at the first rank
    their_masked = {}                          # {function: masked words} of the sibling, as needed

    def their_window(start, end, address):
        if start not in their_masked:
            their_masked[start] = masked_words(function_words(their_image, their_base, start, end))
        masked = their_masked[start]
        offset = (address - start) // 4
        pattern = masked[offset:offset + window]
        if len(pattern) < MIN_WINDOW:          # near the function's end: the window ends there, so start earlier
            offset = max(0, len(masked) - window)
            pattern = masked[offset:]
        return pattern, (address - start) // 4 - offset

    def by_rank(start, hits):
        """The sibling's copies of the same function, in address order: our copy of the same rank."""
        nonlocal their_sigs
        if their_sigs is None:
            their_sigs = compute(their_db, their_image, their_base)
            for a, s in their_sigs.items():
                their_by_signature.setdefault(s, []).append(a)
        copies = sorted(their_by_signature.get(their_sigs.get(start), []))
        if len(copies) == len(hits) and start in copies:
            return [hits[copies.index(start)]]
        return None

    out = []
    for address in addresses:
        i = bisect.bisect_right(starts, address) - 1
        if i < 0 or address >= their_funcs[i][1]:
            # In no function of the sibling's analysis: a window masked from the address itself.
            count = min(window, max(0, (len(their_image) - (address - their_base)) // 4))
            if address < their_base or count < MIN_WINDOW:
                out.append((address, "loose window", []))
                continue
            # In no function of ours either: the whole executable as one stream. (God of War II's kernel-mode store
            # 0x2D4D08, in no function of its analysis, is found in God of War so, 0x29A460.)
            pattern = masked_words(function_words(their_image, their_base, address, address + 4 * count))
            out.append((address, "loose window", our.find(pattern, 0, stream=True)))
            continue
        start, end = their_funcs[i]
        if address == start:
            hits = our.by_signature(signature(their_image, their_base, start, end))
            if len(hits) > 1:
                ranked = by_rank(start, hits)
                if ranked:
                    out.append((address, "function by rank", ranked))
                    continue
            if hits:
                out.append((address, "function", hits))
                continue
        pattern, back = their_window(start, end, address)
        hits = our.find(pattern, back)
        if len(hits) > 1:
            # The whole function present several times in both: the hit of the same rank.
            ranked = by_rank(start, hits)
            if ranked:
                out.append((address, "window by rank", ranked))
                continue
        out.append((address, "window", hits))
    return out


LIBRARY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "signatures", "library.json")
HOT_PATHS_PATH = os.path.join(os.path.dirname(LIBRARY_PATH), "hot_paths.json")


def form_of(program, address: int, window: int = 12) -> dict:
    """A function or code address of a game as a known form (rule 8.2): the function's signature when the address
    starts one, and the masked window from the address (within its function, else from the address itself) - enough
    to find it in another game without the first game's files."""
    import bisect

    database, image, base = program
    funcs = sorted((f["addr"], f["end"]) for f in database["functions"] if f["end"] > f["addr"])
    i = bisect.bisect_right([s for s, _ in funcs], address) - 1
    form = {}
    if i >= 0 and address < funcs[i][1]:
        start, end = funcs[i]
        if address == start:
            form["signature"] = signature(image, base, start, end)
        masked = masked_words(function_words(image, base, start, end))
        offset = (address - start) // 4
        words = masked[offset:offset + window]
        if len(words) < MIN_WINDOW:
            offset = max(0, len(masked) - window)
            words = masked[offset:]
        form["back"] = (address - start) // 4 - offset
    else:
        count = min(window, (len(image) - (address - base)) // 4)
        words = masked_words(function_words(image, base, address, address + 4 * count))
        form["back"] = 0
    form["window_hash"] = window_hash(words)  # a hash only: the toolkit keeps no game's code
    return form


def find_known(ours, entries: list) -> list:
    """Each known entry's place in this game: [(entry, kind, hits)] - by any of its forms' signature first, then by
    their windows (functions, then the whole executable). An entry is a dict with "name" and "forms"."""
    code = Code(ours)
    out = []
    for entry in entries:
        hits, kind = set(), "not found"
        for form in entry["forms"]:
            if "signature" in form:
                found = code.by_signature(form["signature"])
                if found:
                    hits.update(found)
                    kind = "function"
        if not hits:
            for form in entry["forms"]:
                key = form.get("window_hash", "0:")
                if int(key.split(":")[0]) >= MIN_WINDOW:
                    found = code.find_hashed(key, form.get("back", 0), stream=True)
                    if found:
                        hits.update(found)
                        kind = "window"
        out.append((entry, kind, sorted(hits)))
    return out


def load_hot_paths(path: str = HOT_PATHS_PATH) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["hot_paths"]


def save_hot_paths(entries: list, path: str = HOT_PATHS_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"format": 1, "hot_paths": sorted(entries, key=lambda e: e["name"])}, handle, indent=1)
        handle.write("\n")


class Library:
    """Named signatures gathered from every game: signature -> {name: [executables]}.

    Each name records the executables that gave it. Two games naming the same code
    differently leaves the entry ambiguous, and an ambiguous entry names nothing.
    Re-exporting a game first withdraws everything it contributed before, so a
    corrected name replaces the old one instead of joining it.
    """

    def __init__(self, entries=None):
        self.entries = entries or {}

    @classmethod
    def load(cls, path: str = LIBRARY_PATH) -> "Library":
        if not os.path.exists(path):
            return cls()
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle)["functions"])

    def save(self, path: str = LIBRARY_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ordered = {key: {name: sorted(sources) for name, sources in sorted(entry.items())}
                   for key, entry in sorted(self.entries.items())}
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump({"format": 2, "functions": ordered}, handle, indent=1)
            handle.write("\n")

    def withdraw(self, source: str) -> None:
        """Remove every name this executable contributed."""
        for key in list(self.entries):
            entry = self.entries[key]
            for name in list(entry):
                if source in entry[name]:
                    entry[name].remove(source)
                if not entry[name]:
                    del entry[name]
            if not entry:
                del self.entries[key]

    def add(self, key: str, name: str, source: str) -> None:
        sources = self.entries.setdefault(key, {}).setdefault(name, [])
        if source not in sources:
            sources.append(source)

    def sources(self, key: str) -> list:
        return sorted({s for sources in self.entries.get(key, {}).values() for s in sources})

    def name_for(self, key: str):
        """The one name this signature carries, or None if it has none or several."""
        entry = self.entries.get(key)
        if entry and len(entry) == 1:
            return next(iter(entry))
        return None
