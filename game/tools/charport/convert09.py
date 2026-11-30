"""convert09.py <svr09 body JBOY> <WWE '13 template body JBOY> <bones tsv> <out JBOY>

SvR 2009 body model -> WWE '13 body model on the template's skeleton (docs/CHARACTER_MODS.md section 6).
Space: WWE '13 = SvR x 10, y shifted so the soles meet the template's. WWE '13's 4th stream (tangents) is computed.
Materials: each mesh takes the parameter block of the template mesh of its kind (eye, tooth, skin, gear).
"""
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jboy  # noqa: E402

SKIN_GROUPS = ('Jeff', 'Matt', 'body', 'face', 'hand')


def nname(n):
    return n[:16].split(b'\0')[0].decode('latin1')


def load_map(path):
    m = {}
    for line in open(path, encoding='utf-8'):
        if line.startswith('#') or '\t' not in line:
            continue
        a, b = line.rstrip('\n').split('\t')[:2]
        m[a] = b
    return m


def ymax(model):
    return max(struct.unpack('>f', me.s0[28 * v + 4:28 * v + 8])[0] for me in model.meshes for v in range(me.vc))


def strip_tris(idx):
    tris = []
    for i in range(len(idx) - 2):
        a, b, c = idx[i], idx[i + 1], idx[i + 2]
        if a == b or b == c or a == c or 0xFFFF in (a, b, c):
            continue
        tris.append((a, b, c) if i % 2 == 0 else (b, a, c))
    return tris


def tangents(s0, s2, idx, vc):
    P = [struct.unpack('>3f', s0[28 * v:28 * v + 12]) for v in range(vc)]
    N = [struct.unpack('>3f', s0[28 * v + 12:28 * v + 24]) for v in range(vc)]
    U = [struct.unpack('>2f', s2[8 * v:8 * v + 8]) for v in range(vc)]
    T = [[0.0, 0.0, 0.0] for _ in range(vc)]
    for a, b, c in strip_tris(idx):
        if max(a, b, c) >= vc:
            continue
        e1 = [P[b][k] - P[a][k] for k in range(3)]
        e2 = [P[c][k] - P[a][k] for k in range(3)]
        du1, dv1 = U[b][0] - U[a][0], U[b][1] - U[a][1]
        du2, dv2 = U[c][0] - U[a][0], U[c][1] - U[a][1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-12:
            continue
        r = 1.0 / det
        t = [(e1[k] * dv2 - e2[k] * dv1) * r for k in range(3)]
        for v in (a, b, c):
            for k in range(3):
                T[v][k] += t[k]
    out = bytearray()
    for v in range(vc):
        n, t = N[v], T[v]
        d = sum(n[k] * t[k] for k in range(3))
        t = [t[k] - n[k] * d for k in range(3)]
        ln = math.sqrt(sum(x * x for x in t))
        if ln < 1e-8:  # any vector perpendicular to the normal
            t = [n[1], -n[0], 0.0] if abs(n[2]) < 0.9 else [0.0, n[2], -n[1]]
            ln = math.sqrt(sum(x * x for x in t)) or 1.0
        out += struct.pack('>3f', *[x / ln for x in t])
    return bytes(out)


def group_list(second):
    out = []
    for e in second:
        out += [e[:16].split(b'\0')[0].decode('latin1')] * struct.unpack('>I', e[24:28])[0]
    return out


def convert(src, tmpl, bones):
    tnames = [nname(n) for n in tmpl.nodes]
    tix = {n: i for i, n in enumerate(tnames)}
    snames = [nname(n) for n in src.nodes]
    spar = [struct.unpack('>i', n[48:52])[0] for n in src.nodes]

    def target(i):
        while i >= 0:
            n = snames[i]
            if n in bones and bones[n] in tix:
                return tix[bones[n]]
            if n in tix:
                return tix[n]
            i = spar[i]
        return tix.get('Bip', 0)

    node_to = [target(i) for i in range(len(snames))]
    moved = sorted({snames[i] for i in range(len(snames)) if snames[i] not in bones and snames[i] not in tix})
    groups, tgroups = group_list(src.second), group_list(tmpl.second)
    tmats = [me.material.split(b'\0')[0] for me in tmpl.meshes]

    def tmpl_mesh(group):
        if group == 'eye' and 'eye' in tgroups:
            return tmpl.meshes[tgroups.index('eye')]
        if group == 'ha' and 'tooth' in tgroups:
            return tmpl.meshes[tgroups.index('tooth')]
        want = b'yCh_skin' if group in SKIN_GROUPS else b'yCh_gear'
        return tmpl.meshes[tmats.index(want)] if want in tmats else tmpl.meshes[0]

    H = 10.0 * ymax(src) - ymax(tmpl)
    order = ([i for i, g in enumerate(groups) if g == 'eye'] + [i for i, g in enumerate(groups) if g not in ('eye', 'ha')] +
             [i for i, g in enumerate(groups) if g == 'ha'])
    out = []
    for i in order:
        s = src.meshes[i]
        t = tmpl_mesh(groups[i])
        me = jboy.Mesh()
        me.vc, me.vc2, me.w_z = s.vc, s.vc, 0
        me.w1, me.w24, me.w25, me.wstreams, me.w_m0, me.w_m1 = t.w1, t.w24, t.w25, t.wstreams, t.w_m0, t.w_m1
        me.material, me.params, me.prim, me.infl = t.material, t.params, s.prim, s.infl
        pal, slot_map = [], {}
        for k in range(s.npal):  # source palette slots -> WWE '13 nodes (merged when two map to one)
            w = node_to[s.pal[k]] if s.pal[k] < len(node_to) else tix.get('Bip', 0)
            if w not in pal:
                pal.append(w)
            slot_map[k] = pal.index(w)
        assert len(pal) <= 20
        me.npal, me.pal = len(pal), pal + [0xFFFFFFFF] * (20 - len(pal))
        s0 = bytearray(s.s0)
        for v in range(s.vc):
            x, y, z = struct.unpack('>3f', s.s0[28 * v:28 * v + 12])
            struct.pack_into('>3f', s0, 28 * v, 10 * x, 10 * y - H, 10 * z)
        me.s0 = bytes(s0)
        s1 = bytearray(s.s1)
        for q in range(0, len(s1), 8):
            slot = struct.unpack('<I', s1[q:q + 4])[0]
            if slot != 255:
                struct.pack_into('<I', s1, q, slot_map.get(slot, 0))
        me.s1, me.s2, me.idx = bytes(s1), s.s2, s.idx
        me.s3 = tangents(me.s0, me.s2, struct.unpack('>%dH' % (len(s.idx) // 2), s.idx), s.vc)
        cx, cy, cz, rad = struct.unpack('>4f', s.sphere)
        me.sphere = struct.pack('>4f', 10 * cx, 10 * cy - H, 10 * cz, 10 * rad)
        out.append(me)
    m = jboy.Model()
    m.hdr, m.nodes, m.textures, m.tail, m.meshes = tmpl.hdr, tmpl.nodes, tmpl.textures, b'', out
    m.second = []
    for name, sel in (('eye', lambda g: g == 'eye'), ('body', lambda g: g not in ('eye', 'ha')), ('tooth', lambda g: g == 'ha')):
        n = sum(1 for i in order if sel(groups[i]))
        if n:
            m.second.append(name.encode().ljust(16, b'\0') + struct.pack('>IIII', 1, 0, n, 0))
    return m, H, moved


if __name__ == '__main__':
    src = jboy.read(open(sys.argv[1], 'rb').read())
    tmpl = jboy.read(open(sys.argv[2], 'rb').read())
    m, H, moved = convert(src, tmpl, load_map(sys.argv[3]))
    data = jboy.write(m)
    open(sys.argv[4], 'wb').write(data)
    print('meshes', len(m.meshes), 'vertices', sum(me.vc for me in m.meshes), 'y shift', round(H, 2), 'bytes', len(data))
    print('source bones not in the map (weights moved to parents):', len(moved), moved[:14])
    print('materials', [me.material.split(b'\0')[0].decode() for me in m.meshes])
