#!/usr/bin/env python3
"""skin.py <chNNN.pac> <new chNNN.pac>

The skin's shine of a converted wrestler. WWE '13's yCh_skin draws highlight = gloss (normal map alpha) * (g_fSpecLev * lobe * the
vertex colour's grey + g_fSpecLvBase * lobe 2), and the vertex colour's alpha is how much of the wrinkle map shows. The game's own
skin has grey 50 on most of the body (more on flexing muscles) and alpha 0 (up to 40 on faces); SvR 2009's vertices are plain
white, so the first highlight was five times too strong and an angry face lost its own bumps to our flat wrinkle map. Matt Hardy's gloss was
also twice the game's own (0.18 on the back, Triple H '99 0.08), and the sky's reflection follows it: his back was too bright. Sets the
vertices to (alpha 0, grey 50) and brings a skin's mean gloss down to GLOSS; lower ones stay. Clothes, hair, eyes and mouth are not
touched. convert09.py and build09.py do it for new conversions; a second run changes nothing.
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hairalpha  # noqa: E402
import jboy  # noqa: E402
import shine  # noqa: E402
import texpack  # noqa: E402

VERTEX = bytes((0, 50, 50, 50))   # (A R G B)
GLOSS = 0.10


def is_skin(me):
    """A skin mesh, not the mouth's (the same material class with a sharp highlight, its vertices white in the game's files too)."""
    if not me.material.startswith(b'yCh_skin'):
        return False
    pw = [struct.unpack('>f', p[20:24])[0] for p in me.params if p[:16].split(b'\0')[0] == b'g_fSpecPow']
    return not pw or pw[0] < 60


def white(me):
    return all(me.s0[o:o + 4] == b'\xff\xff\xff\xff' for o in range(24, len(me.s0), 28))


def set_vertices(model):
    """Gives a converted model's skin the game's usual vertex colour; how many meshes changed."""
    n = 0
    for me in model.meshes:
        if is_skin(me) and white(me):
            s = bytearray(me.s0)
            for o in range(24, len(s), 28):
                s[o:o + 4] = VERTEX
            me.s0 = bytes(s)
            n += 1
    return n


class Part:
    def __init__(self, meshes):
        self.meshes = meshes


def gloss(normal, models, goal=GLOSS):
    """The normal map (DDS, DXT5) with the skin's mean alpha brought down to goal, all mip levels."""
    al = hairalpha.base_alpha(normal)
    if al is None:
        return normal, None
    w, h, mips = hairalpha.dims(normal)
    mine = [me for m in models for me in m.meshes if is_skin(me)]
    rest = [me for m in models for me in m.meshes if not is_skin(me)]
    mask = bytes(a and not (b or c) for a, b, c in zip(
        hairalpha.area([Part(mine)], w, h, False), hairalpha.area([Part(rest)], w, h, False), hairalpha.area([Part(rest)], w, h, True)))
    n = sum(mask)
    mean = sum(a for a, on in zip(al, mask) if on) / 255.0 / n if n else 0
    if mean <= goal * 1.03:
        return normal, mean
    f, out, p = goal / mean, bytearray(normal), 128
    for _ in range(mips):
        for by in range(0, h, 4):
            for bx in range(0, w, 4):
                if p + 16 > len(out):
                    return bytes(out), mean
                on = [by + y < h and bx + x < w and mask[(by + y) * w + bx + x] for y in range(4) for x in range(4)]
                if any(on):
                    v = hairalpha.block_alpha(out[p:p + 8])
                    out[p:p + 8] = hairalpha.pack_alpha([round(a * f) if o else a for a, o in zip(v, on)])
                p += 16
        nw, nh = max(w // 2, 1), max(h // 2, 1)
        mask = bytes(mask[min(2 * y, h - 1) * w + min(2 * x, w - 1)] for y in range(nh) for x in range(nw))
        w, h = nw, nh
    return bytes(out), mean


def edit(ent, parts):
    out, models = {}, []
    for pid, b in parts.items():
        if b[:4] != b'JBOY':
            continue
        m = jboy.read(b)
        models.append(m)
        if set_vertices(m):
            new = bytearray(b)
            for me in m.meshes:
                at = 8 + me.layout['s0'] + 4
                new[at:at + len(me.s0)] = me.s0
            out[pid] = bytes(new)
            print('  %s part %d: skin vertices set' % (ent, pid))
    if 10 in parts:
        for n, d, e in texpack.read(parts[10]):
            if n.lower() == 'normal':
                new, mean = gloss(d, models)
                print('  %s: mean skin gloss %s' % (ent, 'none' if mean is None else '%.3f%s' % (mean, ' -> %.2f' % GLOSS if new != d else '')))
                if new != d:
                    off = struct.unpack('<I', e[24:28])[0]
                    out[10] = parts[10][:off] + new + parts[10][off + len(d):]
    return out


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    shine.rewrite(sys.argv[1], sys.argv[2], edit)
