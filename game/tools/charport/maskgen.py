"""maskgen.py <out dds> <converted body JBOY> [<converted hair JBOY> ...]

WWE '13's attire "Mask" texture marks what each texel is (template ch322's, 512x512): white = skin, yellow (blue 0) = clothing /
gear, magenta (green 0) = eyes. A source game's AO or nothing in its place made the eyes glow and the skin shine (2026-11-30).
This paints the converted model's own UV layout: every triangle of a mesh in the colour of its material class.
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jboy  # noqa: E402
from convert09 import strip_tris  # noqa: E402
from portraits import write_dds  # noqa: E402

COLOURS = {b'yCh_skin': (255, 255, 255), b'yCh_Reflect': (255, 0, 255), b'yCh_gear': (255, 255, 0),
           b'yCh_Aniso_trans': (255, 255, 0)}  # hair: yellow like the template's (white gave Matt's hair a yellow sheen)


def paint(img, n, tri, col):
    (x0, y0), (x1, y1), (x2, y2) = [(u * n, v * n) for u, v in tri]
    minx, maxx = max(int(min(x0, x1, x2)) - 1, 0), min(int(max(x0, x1, x2)) + 1, n - 1)
    miny, maxy = max(int(min(y0, y1, y2)) - 1, 0), min(int(max(y0, y1, y2)) + 1, n - 1)
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if abs(area) < 1e-9:
        return
    for y in range(miny, maxy + 1):
        for x in range(minx, maxx + 1):
            px, py = x + 0.5, y + 0.5
            w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
            w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
            w2 = 1 - w0 - w1
            if min(w0, w1, w2) >= -0.02:  # (a little bleed over the seams)
                img[y][x] = col + (255,)


def main(model_paths, out, n=512):
    models = [jboy.read(open(p, 'rb').read()) for p in model_paths]
    img = [[(255, 255, 255, 255)] * n for _ in range(n)]
    # skin first, then gear, eyes last (they win where UV islands touch)
    for cls in (b'yCh_skin', b'yCh_gear', b'yCh_Aniso_trans', b'yCh_Reflect'):
        for me in [x for m in models for x in m.meshes]:
            if me.material.split(b'\0')[0] != cls:
                continue
            uv = [struct.unpack('>2f', me.s2[8 * v:8 * v + 8]) for v in range(me.vc)]
            idx = struct.unpack('>%dH' % (len(me.idx) // 2), me.idx)
            for a, b, c in strip_tris(idx):
                if max(a, b, c) < me.vc:
                    paint(img, n, [(uv[a][0] % 1.0, uv[a][1] % 1.0), (uv[b][0] % 1.0, uv[b][1] % 1.0),
                                   (uv[c][0] % 1.0, uv[c][1] % 1.0)], COLOURS[cls])
    write_dds(out, img, n, n)


if __name__ == '__main__':
    # maskgen.py <out dds> <model> [<model> ...]  (the body and its hair)
    main(sys.argv[2:], sys.argv[1])
