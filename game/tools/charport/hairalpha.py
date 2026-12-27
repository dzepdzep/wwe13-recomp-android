#!/usr/bin/env python3
"""hairalpha.py <chNNN.pac> <new chNNN.pac>

Hair transparency of a converted wrestler. WWE '13's see-through character materials (yCh_Aniso_trans hair, yCh_trans) take their
opacity from the NORMAL map's alpha; everywhere else that alpha is the gloss. SvR 2009 keeps the hair's opacity in the COLOUR
map's alpha, so a converted wrestler's hair was drawn with its gloss as opacity: Matt Hardy's long hair at 14-24 %, Jeff's at 6 %
(Triple H '99's own: 75-80 %), only a few strands showed (Flip 2, 2026-12-27). This copies the colour map's alpha into the normal
map's alpha where the see-through meshes' UVs lie, all mip levels. Blue there is the strength of shine and rim light: 1.0 after a
conversion, 0.15 on average on Triple H's hair; the Hardys' hair had a bright outline. It becomes SHINE_MASK. Nothing else changes. build09.py does it for new conversions;
a second run on the same file does no harm.
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jboy  # noqa: E402
import shine  # noqa: E402
import texpack  # noqa: E402


SHINE_MASK = 0.15
BLUE = round(SHINE_MASK * 31)


def dims(dds):
    h, w = struct.unpack('<II', dds[12:20])
    return w, h, max(1, struct.unpack('<I', dds[28:32])[0])


def block_alpha(b):
    a0, a1 = b[0], b[1]
    if a0 > a1:
        t = [a0, a1] + [((7 - i) * a0 + i * a1 + 3) // 7 for i in range(1, 7)]
    else:
        t = [a0, a1] + [((5 - i) * a0 + i * a1 + 2) // 5 for i in range(1, 5)] + [0, 255]
    bits = int.from_bytes(b[2:8], 'little')
    return [t[bits >> (3 * i) & 7] for i in range(16)]


def pack_alpha(v):
    v = [0 if a < 8 else 255 if a > 247 else a for a in v]  # (packs smaller: the entry has to fit its old place)
    hi, lo = max(v), min(v)
    if hi == lo:
        return bytes((hi, lo)) + bytes(6)
    t = [hi, lo] + [((7 - i) * hi + i * lo + 3) // 7 for i in range(1, 7)]
    bits = 0
    for i, a in enumerate(v):
        bits |= min(range(8), key=lambda k: abs(t[k] - a)) << (3 * i)
    return bytes((hi, lo)) + bits.to_bytes(6, 'little')


def base_alpha(dds):
    """The top level's alpha of a DXT5 picture, one bytes row after another; None: it has none."""
    if dds[84:88] != b'DXT5':
        return None
    w, h, _ = dims(dds)
    out, p = bytearray(w * h), 128
    for by in range(0, h, 4):
        for bx in range(0, w, 4):
            v = block_alpha(dds[p:p + 8])
            p += 16
            for y in range(4):
                o = (by + y) * w + bx
                out[o:o + 4] = bytes(v[4 * y:4 * y + 4])
    return out


def area(models, w, h, trans=True):
    """The texels (plus one around) the see-through meshes (or, trans=False, all others) use."""
    from convert09 import strip_tris  # (here: convert09 imports skin, skin imports this)
    m = bytearray(w * h)
    for me in [x for mo in models for x in mo.meshes if (b'trans' in x.material) == trans]:
        uv = [struct.unpack('>2f', me.s2[8 * v:8 * v + 8]) for v in range(me.vc)]
        for tri in strip_tris(struct.unpack('>%dH' % (len(me.idx) // 2), me.idx)):
            if max(tri) >= me.vc:
                continue
            (x0, y0), (x1, y1), (x2, y2) = [(uv[i][0] * w, uv[i][1] * h) for i in tri]
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(ar) < 1e-9:
                continue
            ex = 1.5 * max(abs(x2 - x1), abs(x0 - x2), abs(x1 - x0), abs(y2 - y1), abs(y0 - y2), abs(y1 - y0)) / abs(ar)
            for y in range(int(min(y0, y1, y2)) - 1, int(max(y0, y1, y2)) + 2):
                for x in range(int(min(x0, x1, x2)) - 1, int(max(x0, x1, x2)) + 2):
                    px, py = x + 0.5, y + 0.5
                    a = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / ar
                    b = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / ar
                    if a >= -ex and b >= -ex and 1 - a - b >= -ex:
                        m[y % h * w + x % w] = 1
    return m


def hair_alpha(normal, colour, models):
    """The normal map (DDS) with the colour map's alpha where the models' see-through meshes lie. models: jboy.Model."""
    src = base_alpha(colour)
    if src is None or normal[84:88] != b'DXT5':
        return normal
    w, h, mips = dims(normal)
    cw, ch, _ = dims(colour)
    if cw % w or ch % h:
        raise SystemExit('colour map %dx%d, normal map %dx%d: not a multiple' % (cw, ch, w, h))
    mask, other, fx, fy = area(models, w, h), area(models, w, h, False), cw // w, ch // h
    al = bytearray(w * h)
    for i, on in enumerate(mask):
        if on:
            x, y = i % w * fx, i // w * fy
            al[i] = sum(src[(y + b) * cw + x + a] for b in range(fy) for a in range(fx)) // (fx * fy)
    out, p = bytearray(normal), 128
    for _ in range(mips):
        for by in range(0, max(h, 1), 4):
            for bx in range(0, max(w, 1), 4):
                if p + 16 > len(out):
                    return bytes(out)
                at = [(by + y) * w + bx + x if by + y < h and bx + x < w else -1 for y in range(4) for x in range(4)]
                if any(i >= 0 and mask[i] for i in at):
                    v = block_alpha(out[p:p + 8])
                    new = [al[i] if i >= 0 and mask[i] else o for i, o in zip(at, v)]
                    if new != v:
                        out[p:p + 8] = pack_alpha(new)
                    if sum(i >= 0 and mask[i] for i in at) > sum(i >= 0 and other[i] for i in at):
                        for q in (p + 8, p + 10):  # (the blue of the block's two RGB565 colours)
                            out[q] = out[q] & 0xE0 | BLUE
                p += 16
        nw, nh = max(w // 2, 1), max(h // 2, 1)
        na, nm, no = bytearray(nw * nh), bytearray(nw * nh), bytearray(nw * nh)
        for y in range(nh):
            for x in range(nw):
                q = [min(2 * y + b, h - 1) * w + min(2 * x + a, w - 1) for b in (0, 1) for a in (0, 1)]
                on = [i for i in q if mask[i]]
                no[y * nw + x] = any(other[i] for i in q)
                if on:
                    nm[y * nw + x], na[y * nw + x] = 1, sum(al[i] for i in on) // len(on)
        w, h, al, mask, other = nw, nh, na, nm, no
    return bytes(out)


def edit(ent, parts):
    models = [jboy.read(b) for pid, b in parts.items() if pid in (0, 10000, 20002) and b[:4] == b'JBOY']
    if 10 not in parts or 12 not in parts or not any(b'trans' in me.material for m in models for me in m.meshes):
        return {}
    colour = next((d for n, d, _ in texpack.read(parts[12]) if n.lower() == 'color'), None)
    tex = texpack.read(parts[10])
    if colour is None or colour[84:88] != b'DXT5':
        print('  %s: the colour map has no transparency of its own: left alone' % ent)
        return {}
    for n, d, e in tex:
        if n.lower() == 'normal':
            new = hair_alpha(d, colour, models)
            if new == d:
                print('  %s: nothing to change' % ent)
                return {}
            off = struct.unpack('<I', e[24:28])[0]
            print('  %s: hair transparency copied into the normal map' % ent)
            return {10: parts[10][:off] + new + parts[10][off + len(d):]}
    return {}


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    shine.rewrite(sys.argv[1], sys.argv[2], edit)
