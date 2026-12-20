"""A game's logic-rate sites, once (consolidation A.2): game.json "logic_rate" -> the lifter's immediates and the
port's C++ table (host/include/ps2host/logic_rate.h).

Before, God of War II and God of War each listed their sites twice: the addresses in game.json "immediates" and the
values in a C++ table in overrides.cpp, kept in step only by a static_assert on the count. Now game.json holds them
once:

    "logic_rate": {
        "sites": [
            {"at": "0x00186CC4", "site": "rate_int", "what": "addiu 50"},
            {"at": "0x001B8C00", "site": "rate_hi", "fraction": 0.11, "what": "lui 50.11"},
            {"at": "0x0021B084", "site": "keep", "what": "lui 50.0 (the red souls: not a rate)"},
            {"at": "0x001B8C14", "site": "values", "at60": "keep", "at120": "0x3852", "what": "ori 0x70A4"}
        ],
        "words": [{"at": "0x002D7A48", "word": "rate"}, {"at": "0x002D7A68", "word": "recip"}]
    }

Site kinds are logic_rate.h's helpers: rate_int, rate_hi (fraction optional), rate_lo (fraction), recip_hi,
recip_lo, recip_sq_hi, recip_sq_lo, timer0_hi, timer0_lo, values (at60 / at120: a number or "keep"), keep.
Site k is immediate k: the lifter's "immediates" are the sites' addresses in this order, then any further
"immediates" the game lists (game.py checks that a listed "immediates" starts with the sites, in order).
"""
from __future__ import annotations

KINDS = {
    "rate_int": "RateInt", "rate_hi": "RateHi", "rate_lo": "RateLo",
    "recip_hi": "RecipHi", "recip_lo": "RecipLo", "recip_sq_hi": "RecipSqHi", "recip_sq_lo": "RecipSqLo",
    "timer0_hi": "Timer0Hi", "timer0_lo": "Timer0Lo", "values": "Values", "keep": "Keep",
}
WORDS = {"rate": "Rate", "recip": "Recip"}


def _number(value) -> int:
    return int(value, 0) if isinstance(value, str) else int(value)


def parse(block: dict) -> tuple:
    """(sites, words) of a "logic_rate" block, checked: sites as dicts with "at" a number, words as (at, kind).
    ValueError names the first wrong entry."""
    sites, words = [], []
    for n, site in enumerate(block.get("sites", [])):
        kind = site.get("site")
        if kind not in KINDS:
            raise ValueError("logic_rate site %d: unknown kind %r" % (n, kind))
        if "at" not in site:
            raise ValueError("logic_rate site %d: no \"at\"" % n)
        entry = dict(site, at=_number(site["at"]))
        if kind == "rate_lo" and "fraction" not in site:
            raise ValueError("logic_rate site %d: rate_lo needs its fraction" % n)
        if kind == "values":
            for rate in ("at60", "at120"):
                if rate not in site:
                    raise ValueError("logic_rate site %d: values needs %s" % (n, rate))
                entry[rate] = None if site[rate] == "keep" else _number(site[rate])
        sites.append(entry)
    seen = set()
    for site in sites:
        if site["at"] in seen:
            raise ValueError("logic_rate: 0x%08X listed twice" % site["at"])
        seen.add(site["at"])
    for n, word in enumerate(block.get("words", [])):
        if word.get("word") not in WORDS or "at" not in word:
            raise ValueError("logic_rate word %d: needs \"at\" and \"word\" (rate or recip)" % n)
        words.append((_number(word["at"]), word["word"]))
    return sites, words


def immediates(block: dict, listed: list) -> list:
    """The game's immediates: the sites' addresses, then what `listed` ("immediates", numbers) adds after them.
    A `listed` that names the sites must name them first and in the same order (site k = immediate k)."""
    sites, _words = parse(block)
    addresses = [site["at"] for site in sites]
    if listed[:len(addresses)] == addresses:
        return list(listed)
    if set(addresses) & set(listed):
        raise ValueError("game.json \"immediates\" names logic_rate sites out of their order: list the sites first, "
                         "in logic_rate order, or leave them out of \"immediates\"")
    return addresses + list(listed)


def _what(site: dict) -> str:
    text = "0x%X" % site["at"]
    return text + (" " + site["what"] if site.get("what") else "")


def _c_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _value(value) -> str:
    return "kKeep" if value is None else "0x%X" % value


def site_cpp(site: dict) -> str:
    helper = KINDS[site["site"]]
    what = _c_string(_what(site))
    if helper == "Values":
        return "Values(%s, %s, %s)" % (_value(site["at60"]), _value(site["at120"]), what)
    if helper in ("RateHi", "RateLo") and site.get("fraction"):
        return "%s(%s, %s)" % (helper, what, repr(float(site["fraction"])))
    if helper == "RateLo":
        return "RateLo(%s, 0.0)" % what
    return "%s(%s)" % (helper, what)


def table_cpp(block: dict, source: str) -> str:
    """The port's include: kLogicRateSites / kLogicRateWords / kLogicRateSpec for logic_rate::Apply."""
    sites, words = parse(block)
    lines = [
        "// Generated by engine/tools/logic_rate_sites.py from %s \"logic_rate\" (consolidation A.2): do not edit," % source,
        "// change game.json and run the tool again. Site k = immediate k.",
        "namespace {",
        "using namespace ps2host::logic_rate;",
        "const Site kLogicRateSites[] = {",
    ]
    lines += ["    %s," % site_cpp(site) for site in sites]
    lines.append("};")
    if words:
        lines.append("const DataWord kLogicRateWords[] = {")
        lines += ["    {0x%08Xu, Word::%s}," % (at, WORDS[kind]) for at, kind in words]
        lines.append("};")
        words_ref = "kLogicRateWords, %d" % len(words)
    else:
        words_ref = "nullptr, 0"
    lines.append("const Spec kLogicRateSpec = {kLogicRateSites, %d, %s};" % (len(sites), words_ref))
    lines.append("}  // namespace")
    return "\n".join(lines) + "\n"
