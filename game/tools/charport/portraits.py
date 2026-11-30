"""Select-screen pictures for a converted superstar, in WWE '13's sizes, from the source game's own pictures.

WWE '13 (menuHD.pac): SSFA/<id> and SSFB/<id> 512x512 DXT5 (chest-up render), SSFC/<id> 256x256 DXT5 (fuller body),
MENU/SSFD: a PACH of 64x64 DXT5 grid faces keyed by id. SvR 2009 (DLC_HD.pac MENU/SSFA-SSFC, PACHs keyed by id): SSFA /
SSFB 256x512 (full render), SSFC 256x256 (chest-up). Plain DDS, little-endian DXT blocks (no Xbox 360 byte swap).

  python3 portraits.py <svr SSFA dds> <svr SSFC dds> <out dir> [face box x,y,size in the SSFC picture]

Writes SSFA.dds, SSFB.dds, SSFC.dds, icon.dds and PNG-free previews are left to the caller. Plain Python, no libraries.
"""
import os
import struct
import sys


# ------------------------------------------------------------------ DXT5
def _c565(c):
    r, g, b = (c >> 11) & 31, (c >> 5) & 63, c & 31
    return (r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2)


def decode_dxt5(data, w, h):
    px = [[(0, 0, 0, 0)] * w for _ in range(h)]
    p = 0
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            a0, a1 = data[p], data[p + 1]
            abits = int.from_bytes(data[p + 2:p + 8], 'little')
            al = [a0, a1] + ([((6 - i) * a0 + (i + 1) * a1) // 7 for i in range(6)] if a0 > a1 else
                             [((4 - i) * a0 + (i + 1) * a1) // 5 for i in range(4)] + [0, 255])
            c0, c1 = struct.unpack('<HH', data[p + 8:p + 12])
            cbits = struct.unpack('<I', data[p + 12:p + 16])[0]
            e0, e1 = _c565(c0), _c565(c1)
            cl = [e0, e1, tuple((2 * a + b) // 3 for a, b in zip(e0, e1)), tuple((a + 2 * b) // 3 for a, b in zip(e0, e1))]
            for i in range(16):
                x, y = bx + (i & 3), by + (i >> 2)
                if x < w and y < h:
                    c = cl[(cbits >> (2 * i)) & 3]
                    px[y][x] = (c[0], c[1], c[2], al[(abits >> (3 * i)) & 7])
            p += 16
    return px


def _to565(c):
    return (min(31, (c[0] * 31 + 127) // 255) << 11) | (min(63, (c[1] * 63 + 127) // 255) << 5) | min(31, (c[2] * 31 + 127) // 255)


def encode_dxt5(px, w, h):
    out = bytearray()
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            blk = [px[min(by + (i >> 2), h - 1)][min(bx + (i & 3), w - 1)] for i in range(16)]
            # alpha: 8-value ramp between max and min
            amax, amin = max(p[3] for p in blk), min(p[3] for p in blk)
            if amax == amin:
                out += bytes((amax, amin)) + bytes(6)
            else:
                ramp = [amax, amin] + [((6 - i) * amax + (i + 1) * amin) // 7 for i in range(6)]
                bits = 0
                for i, p in enumerate(blk):
                    k = min(range(8), key=lambda j: abs(ramp[j] - p[3]))
                    bits |= k << (3 * i)
                out += bytes((amax, amin)) + bits.to_bytes(6, 'little')
            # colour: endpoints = the extremes along luminance (of the visible texels)
            vis = [p for p in blk if p[3] > 8] or blk
            lum = lambda p: p[0] * 299 + p[1] * 587 + p[2] * 114
            hi, lo = max(vis, key=lum), min(vis, key=lum)
            c0, c1 = _to565(hi), _to565(lo)
            if c0 < c1:
                c0, c1, hi, lo = c1, c0, lo, hi
            if c0 == c1:
                out += struct.pack('<HHI', c0, c1, 0)
                continue
            e0, e1 = _c565(c0), _c565(c1)
            pal = [e0, e1, tuple((2 * a + b) // 3 for a, b in zip(e0, e1)), tuple((a + 2 * b) // 3 for a, b in zip(e0, e1))]
            bits = 0
            for i, p in enumerate(blk):
                k = min(range(4), key=lambda j: sum((pal[j][t] - p[t]) ** 2 for t in range(3)))
                bits |= k << (2 * i)
            out += struct.pack('<HHI', c0, c1, bits)
    return bytes(out)


def dds_header(w, h):
    """The header WWE '13's own select pictures carry: DXT5, no mipmaps, linear size."""
    hdr = bytearray(128)
    hdr[0:4] = b'DDS '
    struct.pack_into('<IIIIII', hdr, 4, 124, 0x81007, h, w, w * h, 0)
    struct.pack_into('<II', hdr, 76, 32, 4)  # pixel format: size, DDPF_FOURCC
    hdr[84:88] = b'DXT5'
    struct.pack_into('<I', hdr, 108, 0x1000)  # caps: texture
    return bytes(hdr)


def read_dds(path):
    d = open(path, 'rb').read()
    h, w = struct.unpack('<II', d[12:20])
    assert d[84:88] == b'DXT5', d[84:88]
    return decode_dxt5(d[128:], w, h), w, h


def write_dds(path, px, w, h):
    open(path, 'wb').write(dds_header(w, h) + encode_dxt5(px, w, h))


# ------------------------------------------------------------------ resampling
def sample(px, w, h, x, y):
    """Bilinear, premultiplied by alpha so transparent edges do not bleed colour."""
    x = min(max(x, 0.0), w - 1.0)
    y = min(max(y, 0.0), h - 1.0)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    acc = [0.0, 0.0, 0.0, 0.0]
    for (xx, yy, wt) in ((x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)), (x0, y1, (1 - fx) * fy), (x1, y1, fx * fy)):
        p = px[yy][xx]
        a = p[3] / 255.0
        acc[0] += p[0] * a * wt
        acc[1] += p[1] * a * wt
        acc[2] += p[2] * a * wt
        acc[3] += a * wt
    if acc[3] <= 1e-6:
        return (0, 0, 0, 0)
    return (int(acc[0] / acc[3] + .5), int(acc[1] / acc[3] + .5), int(acc[2] / acc[3] + .5), int(acc[3] * 255 + .5))


def fit(px, w, h, box, ow, oh):
    """Resample the source box (x, y, bw, bh) onto an ow x oh picture (box averaged by supersampling 2x2)."""
    bx, by, bw, bh = box
    out = []
    for y in range(oh):
        row = []
        for x in range(ow):
            ss = [sample(px, w, h, bx + (x + dx) * bw / ow, by + (y + dy) * bh / oh) for dx in (0.25, 0.75) for dy in (0.25, 0.75)]
            a = sum(s[3] for s in ss)
            if a == 0:
                row.append((0, 0, 0, 0))
            else:
                row.append(tuple(int(sum(s[t] * s[3] for s in ss) / a + .5) for t in range(3)) + (a // 4,))
        out.append(row)
    return out


def main(svr_a, svr_c, out_dir, face=None):
    os.makedirs(out_dir, exist_ok=True)
    full, fw, fh = read_dds(svr_a)      # 256x512 full render
    chest, cw, ch = read_dds(svr_c)     # 256x256 chest-up
    big = fit(chest, cw, ch, (0, 0, cw, ch), 512, 512)                     # WWE '13 SSFA / SSFB: chest-up, 512
    write_dds(os.path.join(out_dir, 'SSFA.dds'), big, 512, 512)
    write_dds(os.path.join(out_dir, 'SSFB.dds'), big, 512, 512)
    small = [[(0, 0, 0, 0)] * 256 for _ in range(256)]                     # WWE '13 SSFC: the full render, 128x256, centred
    part = fit(full, fw, fh, (0, 0, fw, fh), 128, 256)
    for y in range(256):
        small[y][64:192] = part[y]
    write_dds(os.path.join(out_dir, 'SSFC.dds'), small, 256, 256)
    fx, fy, fs = face or (90, 28, 80)                                      # the face in the chest-up picture (forehead to chin)
    icon = fit(chest, cw, ch, (fx, fy, fs, fs), 64, 64)
    bg = (52, 54, 70)                                                      # grid faces are opaque: over the select screen's dark grey
    for row in icon:
        for i, p in enumerate(row):
            a = p[3] / 255.0
            row[i] = tuple(int(p[t] * a + bg[t] * (1 - a) + .5) for t in range(3)) + (255,)
    write_dds(os.path.join(out_dir, 'icon.dds'), icon, 64, 64)


if __name__ == '__main__':
    face = tuple(int(v) for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else None
    main(sys.argv[1], sys.argv[2], sys.argv[3], face)
