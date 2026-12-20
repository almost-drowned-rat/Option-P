#!/usr/bin/env python3
"""Black bars in pictures that already exist (consolidation C.15; port rule R29, the maintainer 2026-11-18):
gameplay shows NO black bars at any offered aspect ratio; menus and movies may keep a 4:3 picture with bars at the
sides (pillarbox). Read only: runkit's frames (build/runs/<run>/frames/*.bmp), F12 captures (data/captures),
window captures.

    python engine/tools/black_bars.py <pictures or folders> [--gameplay | --menu] [--each]

A row or column counts as a bar when no pixel in it is brighter than --level (default 6 of 255, near black: a dark
scene's sky is darker than the eye thinks, so only near-zero counts) - measured from each edge inward. A dark
gameplay picture can have such a row by chance; a bar is the picture's frame, so the set's bar is the SMALLEST
of its pictures' (a bar every picture has). --each prints every picture's own.

  --gameplay  FAIL on any bar (top, bottom, left, right) of the set
  --menu      FAIL on a bar at the top or bottom; bars at the sides only where the picture between them is 4:3
              (within --tolerance, default 2 %)
  neither     the bars printed, nothing judged

Exit 1 on a FAIL.
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image

PICTURE_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".tga")


def pictures(paths: list) -> list:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(PICTURE_EXT))
        else:
            out.append(p)
    return out


def bars(image: Image.Image, level: int = 6) -> dict:
    """{top, bottom, left, right} rows / columns of near black from each edge, and the size."""
    gray = image.convert("L")
    w, h = gray.size
    px = gray.load()
    # the brightest pixel of each row / column (a bar's is <= level)
    row_max = [max(px[x, y] for x in range(0, w, 1)) for y in range(h)]
    col_max = [max(px[x, y] for y in range(0, h, 1)) for x in range(w)]

    def run(values):
        n = 0
        for v in values:
            if v > level:
                break
            n += 1
        return n

    top, left = run(row_max), run(col_max)
    if top == h:                                    # all black: no picture, no bars to speak of
        return {"top": 0, "bottom": 0, "left": 0, "right": 0, "width": w, "height": h, "black": True}
    return {"top": top, "bottom": run(reversed(row_max)), "left": left, "right": run(reversed(col_max)),
            "width": w, "height": h, "black": False}


def common(measured: list) -> dict:
    """The set's bars: each edge's smallest over the (not all black) pictures."""
    real = [m for m in measured if not m["black"]]
    if not real:
        return {}
    out = {k: min(m[k] for m in real) for k in ("top", "bottom", "left", "right")}
    out["width"], out["height"] = real[0]["width"], real[0]["height"]
    return out


def judge(b: dict, mode: str, tolerance: float = 0.02) -> list:
    """The FAIL lines for the set's bars `b` in `mode` (gameplay / menu)."""
    if not b or not mode:
        return []
    out = []
    edges = {k: b[k] for k in ("top", "bottom", "left", "right") if b[k]}
    if mode == "gameplay":
        for k, v in edges.items():
            out.append("%d rows / columns of black at the %s in gameplay (R29: none at any aspect)" % (v, k))
    elif mode == "menu":
        for k in ("top", "bottom"):
            if b[k]:
                out.append("%d rows of black at the %s (menus / movies: only a 4:3 pillarbox)" % (b[k], k))
        if b["left"] or b["right"]:
            inner_w = b["width"] - b["left"] - b["right"]
            inner_h = b["height"] - b["top"] - b["bottom"]
            shape = inner_w / max(inner_h, 1)
            if abs(shape - 4 / 3) > 4 / 3 * tolerance:
                out.append("bars at the sides around a %.3f:1 picture, not 4:3 (1.333)" % shape)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="pictures, or folders of them (one set)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gameplay", action="store_true", help="no bars at all")
    mode.add_argument("--menu", action="store_true", help="a 4:3 pillarbox at most")
    ap.add_argument("--level", type=int, default=6, help="the brightest a bar's pixel may be (0-255)")
    ap.add_argument("--tolerance", type=float, default=0.02, help="--menu: how near 4:3 the picture must be")
    ap.add_argument("--each", action="store_true", help="every picture's own bars too")
    args = ap.parse_args(argv)
    files = pictures(args.paths)
    if not files:
        print("black_bars: no pictures")
        return 2
    measured = []
    for f in files:
        with Image.open(f) as im:
            m = bars(im, args.level)
        measured.append(m)
        if args.each:
            print("  %s: %dx%d top %d bottom %d left %d right %d%s" % (os.path.basename(f), m["width"], m["height"],
                  m["top"], m["bottom"], m["left"], m["right"], " (all black)" if m["black"] else ""))
    b = common(measured)
    black = sum(1 for m in measured if m["black"])
    if not b:
        print("black_bars: %d pictures, all black" % len(files))
        return 2
    print("black_bars: %d pictures (%d all black, left out), %dx%d: bars every picture has - top %d bottom %d left %d "
          "right %d" % (len(files), black, b["width"], b["height"], b["top"], b["bottom"], b["left"], b["right"]))
    fails = judge(b, "gameplay" if args.gameplay else "menu" if args.menu else "", args.tolerance)
    for f in fails:
        print("  FAIL  " + f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
