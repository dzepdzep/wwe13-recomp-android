#!/usr/bin/env python3
"""List guest addresses in game/k14rdr/src that are still 2K14's.

WWE '13's image is 0x82000000-0x836C0000 (wwe13_pch.h REX_IMAGE_BASE / REX_IMAGE_SIZE). Past it the recompiler keeps its
indirect-call table, so a 2K14 data address there reads host pointers, not game data. Two kinds of hits:
  out-of-image : a constant in 0x836C0000-0x84000000 (certainly 2K14's, or a mistake).
  known-k14    : a constant that the port maps (addr_map_final / rest_map_v2 / addr_map_v4 list it as a 2K14 address with
                 another WWE '13 address) on a line that does not carry the mapped value.
Only code is scanned: comments, string literals and /* */ blocks are skipped. In-image 2K14 constants that no map
knows (e.g. rdata floats of a file that was never ported) are NOT found: read the file.

Usage: python3 tools/k14port/audit_unported.py [repo root]
"""
import glob
import os
import re
import sys

IMAGE_END = 0x836C0000


def load_maps(root):
    m = {}
    for name in ("addr_map_v4.tsv", "rest_map_v2.tsv", "addr_map_final.tsv"):
        path = os.path.join(root, "tools", "k14port", name)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="ignore"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0] != "k14":
                m.setdefault(p[0].upper(), (p[2].upper(), " ".join(p[3:])[:60]))
    return m


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
    maps = load_maps(root)
    w13_values = {v[0] for v in maps.values()}
    hits = 0
    for path in sorted(glob.glob(os.path.join(root, "game", "k14rdr", "src", "**", "*.[hc]*"), recursive=True)):
        if os.sep + "spv" + os.sep in path:
            continue
        rel = os.path.relpath(path, root)
        in_block = False
        for no, line in enumerate(open(path, encoding="utf-8", errors="ignore"), 1):
            code = line
            if in_block:
                if "*/" not in code:
                    continue
                code = code.split("*/", 1)[1]
                in_block = False
            code = re.sub(r"/\*.*?\*/", "", code)
            if "/*" in code:
                code, in_block = code.split("/*", 1)[0], True
            code = code.split("//")[0]
            code = re.sub(r'"(\\.|[^"\\])*"', '""', code)
            for a in re.findall(r"0x(8[0-9A-Fa-f]{7})[uU]?[lL]*\b", code):
                v, A = int(a, 16), a.upper()
                if IMAGE_END <= v < 0x84000000:
                    print(f"out-of-image  {rel}:{no}  0x{A}")
                    hits += 1
                elif A in maps and maps[A][0] != A and A not in w13_values:
                    print(f"known-k14     {rel}:{no}  0x{A} -> {maps[A][0]} ({maps[A][1]})")
                    hits += 1
    print(f"{hits} hit(s)")


if __name__ == "__main__":
    main()
