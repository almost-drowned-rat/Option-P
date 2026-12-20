#!/usr/bin/env python3
"""Raw RGBA dumps as PNGs to look at: the GPU renderer's texture dumps, or any file of 4 bytes a pixel.

A run with PS2HOST_GPU_TEXDUMP=<TBP, hex> writes each decode of the texture there as the GPU has it,
gpu_tex_<n>_<primitive>.rgba in the run's folder, and one line a dump on stderr with its size:

    [texdump] <n>_<primitive>: frame <f> <W>x<H> psm ...

A .rgba file has no header, so the sizes come from the run's log (or from --size):

    python engine/tools/rgba_to_png.py <folder> <run.log>        every dump the log names: gpu_tex_<name>.png beside it
    python engine/tools/rgba_to_png.py --size 256x128 a.rgba [b.rgba ...]   files of a known size: a.png beside each

Alpha is dropped: the PNG shows the texels' colour (a PS2 texture's alpha is often 0 or 0x80 everywhere, and the
picture would be empty or half-transparent). A file shorter than its size says is skipped with a line.
(ZOE's tools/m3/rgba_to_png.py, for every port.)
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import framediff  # noqa: E402  (write_png)

# "[texdump] 3_17: frame 4812 256x128 psm 13, ..." - and the older form without the frame (ZOE's logs).
TEXDUMP = re.compile(r"\[texdump\] (\S+): (?:frame \d+ )?(\d+)x(\d+)")


def log_sizes(log: str) -> dict:
    """{dump name: (width, height)} from a run log's [texdump] lines."""
    sizes = {}
    with open(log, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            found = TEXDUMP.match(line)
            if found:
                sizes[found.group(1)] = (int(found.group(2)), int(found.group(3)))
    return sizes


def convert(source: str, target: str, width: int, height: int) -> bool:
    """One RGBA file as an RGB PNG; False (and a line) when the file is too short for the size."""
    with open(source, "rb") as handle:
        data = handle.read(width * height * 4)
    if width <= 0 or height <= 0 or len(data) < width * height * 4:
        print("%s: %d bytes, %dx%d needs %d - skipped" % (source, len(data), width, height, width * height * 4))
        return False
    pixels = bytearray(width * height * 3)                  # (b, g, r), as framediff.write_png takes them
    pixels[0::3] = data[2::4]
    pixels[1::3] = data[1::4]
    pixels[2::3] = data[0::4]
    framediff.write_png(target, width, height, pixels)
    print("%s %dx%d" % (target, width, height))
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="<folder> <run.log>, or with --size: the .rgba files")
    parser.add_argument("--size", help="WxH of the files given (no log needed)")
    args = parser.parse_args(argv)
    done = 0
    if args.size:
        found = re.fullmatch(r"(\d+)x(\d+)", args.size)
        if not found:
            parser.error("--size takes WxH, as 256x128")
        for path in args.paths:
            done += convert(path, os.path.splitext(path)[0] + ".png", int(found.group(1)), int(found.group(2)))
    else:
        if len(args.paths) != 2:
            parser.error("give <folder> <run.log>, or --size WxH and the files")
        folder, log = args.paths
        sizes = log_sizes(log)
        if not sizes:
            print("%s: no [texdump] line with a size" % log)
        for name, (width, height) in sorted(sizes.items()):
            source = os.path.join(folder, "gpu_tex_%s.rgba" % name)
            if os.path.exists(source):
                done += convert(source, os.path.join(folder, "gpu_tex_%s.png" % name), width, height)
    print("%d PNGs written" % done)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
