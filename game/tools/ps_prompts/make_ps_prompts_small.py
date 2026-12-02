#!/usr/bin/env python3
"""The in-match prompt icons that are textures of their own (not cells of the big icon sheets): the reversal prompt over a
wrestler's head (64x64, RT), the 64x32 ones (Y, B, LB) and the signature / finisher Y, pin B and RS prompts (128x32, 256x32). Writes src/ps_prompts_small_data.h with one whole-texture
patch per icon, made from OUR PlayStation artwork already in src/ps_prompts_data.h (make_ps_prompts.py), resampled and
centred on where the game's icon sits (its alpha bounding box). Plain Python, no libraries.

  python3 make_ps_prompts_small.py <ps_prompts_data.h> <dds dir> <out header>

<dds dir> = textures written by the game with WWE13_DDS_DUMP=<dir> (from the user's own disc; they stay local). Only the
size, the FNV-1a hash of each texture's pixels and the bounding box of its icon are taken from them.
"""
import os, re, struct, sys

# texture file (from the dump) -> our icon (a cell of sheet 0 in ps_prompts_data.h, by its x, y), pixels to grow the box by
TARGETS = {
    "64x64_DXT5_fc0e5455252205ed.dds": ("R2", (76, 216), 8),   # reversal prompt (RT); grown 8 px a side (the game's RT text overflows its key)
    "64x32_DXT5_35049f336550b5c2.dds": ("triangle", (64, 0), 0),  # Y
    "64x32_DXT5_95d641d12d2ae9ea.dds": ("circle", (128, 0), 0),   # B
    "64x32_DXT5_8e77d33b27450425.dds": ("L1", (0, 180), 0),       # LB
    "64x32_DXT5_cf74c4d218193c63.dds": ("L1", (0, 180), 0),       # LB
    # 2026-12-02: prompts still showing Xbox icons in a match (signature / finisher Y, pin B, RS)
    "128x32_DXT5_ca55ec3da6dd7ef2.dds": ("triangle", (64, 0), 0),  # Y (signature / finisher prompt)
    "256x32_DXT5_3b92fc1aa01a838a.dds": ("circle", (128, 0), 0),   # B (pin prompt)
    "256x32_DXT5_bbfe7139f2d0feea.dds": ("circle", (128, 0), 0),   # B
    "128x32_DXT5_7d86178f12a7bace.dds": ("R", (64, 40), 0),        # RS
}


def fnv(b):
    h = 0xcbf29ce484222325
    for c in b:
        h = ((h ^ c) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def decode_dxt5_alpha(data, w, h):
    a = [0] * (w * h)
    p = 0
    for by in range(h // 4):
        for bx in range(w // 4):
            a0, a1 = data[p], data[p + 1]
            t = [a0, a1] + [0] * 6
            if a0 > a1:
                for i in range(1, 7):
                    t[i + 1] = ((7 - i) * a0 + i * a1) // 7
            else:
                for i in range(1, 5):
                    t[i + 1] = ((5 - i) * a0 + i * a1) // 5
                t[6], t[7] = 0, 255
            bits = int.from_bytes(data[p + 2:p + 8], "little")
            for i in range(16):
                a[(by * 4 + i // 4) * w + bx * 4 + i % 4] = t[(bits >> (3 * i)) & 7]
            p += 16
    return a


def bbox(alpha, w, h, thr):
    xs = [i % w for i, v in enumerate(alpha) if v > thr]
    ys = [i // w for i, v in enumerate(alpha) if v > thr]
    return (min(xs), min(ys), max(xs) + 1, max(ys) + 1) if xs else (0, 0, w, h)


def parse_art(header):
    src = open(header, encoding="utf-8").read()
    arrays = {m.group(1): bytes(int(v) for v in m.group(2).split(","))
              for m in re.finditer(r"static const uint8_t (k_p\d+)\[\] = \{([0-9,]+)\};", src)}
    art = {}
    for m in re.finditer(r"\{(\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (k_p\d+)\}", src):
        sheet, x, y, w, h, mode, name = m.groups()
        if sheet == "0" and mode == "0":
            art[(int(x), int(y))] = (int(w), int(h), arrays[name])
    return art


def sample(rgba, w, h, x, y):
    """Bilinear, premultiplied. x, y in source pixels (centres at +0.5)."""
    x -= 0.5; y -= 0.5
    x0, y0 = int(x // 1), int(y // 1)
    fx, fy = x - x0, y - y0
    acc = [0.0] * 4
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xx, yy = min(max(x0 + dx, 0), w - 1), min(max(y0 + dy, 0), h - 1)
            o = (yy * w + xx) * 4
            a = rgba[o + 3] / 255.0
            k = wx * wy
            acc[0] += rgba[o] * a * k; acc[1] += rgba[o + 1] * a * k; acc[2] += rgba[o + 2] * a * k; acc[3] += a * k
    if acc[3] <= 1e-6:
        return (0, 0, 0, 0)
    return (round(acc[0] / acc[3]), round(acc[1] / acc[3]), round(acc[2] / acc[3]), round(acc[3] * 255))


def place(art, tw, th, box):
    aw, ah, argba = art
    ax0, ay0, ax1, ay1 = bbox([argba[i * 4 + 3] for i in range(aw * ah)], aw, ah, 8)
    bw, bh = box[2] - box[0], box[3] - box[1]
    s = min(bw / (ax1 - ax0), bh / (ay1 - ay0))
    dw, dh = (ax1 - ax0) * s, (ay1 - ay0) * s
    ox, oy = box[0] + (bw - dw) / 2, box[1] + (bh - dh) / 2
    out = bytearray(tw * th * 4)
    for y in range(th):
        for x in range(tw):
            u, v = (x + 0.5 - ox) / s + ax0, (y + 0.5 - oy) / s + ay0
            if u < ax0 - 1 or v < ay0 - 1 or u > ax1 + 1 or v > ay1 + 1:
                continue
            out[(y * tw + x) * 4:(y * tw + x) * 4 + 4] = bytes(sample(argba, aw, ah, u, v))
    return bytes(out)


def main():
    header, ddir, out = sys.argv[1:4]
    art = parse_art(header)
    sheets, patches, arrays = [], [], []
    for n, (fname, (kind, cell, grow)) in enumerate(sorted(TARGETS.items())):
        d = open(os.path.join(ddir, fname), "rb").read()
        th, tw = struct.unpack_from("<II", d, 12)
        assert d[84:88] == b"DXT5", fname
        px = d[128:128 + tw * th]
        b = bbox(decode_dxt5_alpha(px, tw, th), tw, th, 40)
        box = (max(0, b[0] - grow), max(0, b[1] - grow), min(tw, b[2] + grow), min(th, b[3] + grow))
        sheets.append((tw, th, fnv(px), kind, box))
        arrays.append(place(art[cell], tw, th, box))
        patches.append((n, 0, 0, tw, th, 0, f"k_s{n}"))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Generated by tools/ps_prompts/make_ps_prompts_small.py from our own PlayStation artwork (ps_prompts_data.h). Do not edit.\n")
        f.write("// The in-match prompt icons that are textures of their own: whole-texture patches.\n#pragma once\n#include \"ps_prompts_data.h\"\n")
        f.write("namespace wwe13_ps_small {\nusing wwe13_ps::Sheet;\nusing wwe13_ps::Patch;\nstatic const Sheet kSheets[] = {\n")
        for tw, th, h, kind, box in sheets:
            f.write(f"  {{{tw}, {th}, 0x{h:016x}ull}},  // {kind}, game icon at {box}\n")
        f.write("};\n")
        for n, a in enumerate(arrays):
            f.write(f"static const uint8_t k_s{n}[] = {{{','.join(str(b) for b in a)}}};\n")
        f.write("static const Patch kPatches[] = {\n")
        for p in patches:
            f.write("  {%d, %d, %d, %d, %d, %d, %s},\n" % p)
        f.write("};\n}  // namespace wwe13_ps_small\n")
    for tw, th, h, kind, box in sheets:
        print(f"{tw}x{th} {h:016x} -> {kind} in {box}")


if __name__ == "__main__":
    main()
