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
import shine  # noqa: E402
import skin  # noqa: E402

TEETH = ('ha', 'mouth', 'teeth', 'tooth')


def kind(group):
    """eye / teeth / skin / gear for a SvR mesh group name (Jeff: 'Jeff', 'ha'; Matt: 'objmatt_body', 'mouth'). SvR's 'hand'
    groups are sleeves / gloves: clothing."""
    g = group.lower()
    if g == 'eye':
        return 'eye'
    if g in TEETH:
        return 'teeth'
    if 'body' in g or g in ('jeff', 'matt', 'face', 'skin'):
        return 'skin'
    return 'gear'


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


def _rot(e):
    """Row-vector rotation of the JBOY node euler angles (R = Rz Ry Rx; game/k14rdr/src/assets/asset_model.h)."""
    cx, sx, cy, sy, cz, sz = math.cos(e[0]), math.sin(e[0]), math.cos(e[1]), math.sin(e[1]), math.cos(e[2]), math.sin(e[2])
    rx = [[1, 0, 0], [0, cx, sx], [0, -sx, cx]]
    ry = [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]
    rz = [[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]]
    mul = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(mul(rx, ry), rz)


def world(nodes):
    """(rotation, position) in model space per node."""
    out = []
    for i, n in enumerate(nodes):
        t = struct.unpack('>3f', n[16:28])
        r = _rot(struct.unpack('>3f', n[32:44]))
        p = struct.unpack('>i', n[48:52])[0]
        if 0 <= p < i:
            pr, pt = out[p]
            wr = [[sum(r[a][k] * pr[k][b] for k in range(3)) for b in range(3)] for a in range(3)]
            wt = [sum(t[k] * pr[k][b] for k in range(3)) + pt[b] for b in range(3)]
        else:
            wr, wt = r, list(t)
        out.append((wr, wt))
    return out


def joint_pairs(tmpl, src, bones, tix):
    """WWE '13 node index -> SvR node index, for joints whose pivot means the same in both rigs (same-named face joints first;
    not SvR's helpers, and not the root / pelvis / lower spine: SvR's koshi is the lower back, WWE '13's Bip Pelvis is at hips)."""
    sidx = {nname(n): i for i, n in enumerate(src.nodes)}
    inv = {n: n for n in tix if n in sidx}
    keep = {'Bip', 'Bip Pelvis', 'Bip Spine'}
    for s, w in bones.items():  # (file order: the body joints come before the face lines that also point at Bip Head)
        if s.endswith('*') or s.startswith(('k_', 'kl_', 'kr_')) or w not in tix or s not in sidx or w in keep:
            continue
        inv.setdefault(w, s)
    return {tix[w]: sidx[s] for w, s in inv.items()}


def retarget(meshes, tmpl, src, bones, tix, H):
    """Move the converted skin onto WWE '13's skeleton (kept as it is): each vertex by the weighted offsets between its bones'
    WWE '13 joints and the source's joints. WWE '13 animates the bones where its animations (scaled by the record's body size)
    put them, not where a model's node table says; a model whose joints were moved instead (fit_skeleton, 2026-11-30) got a
    pinched neck, a fold across the collarbones and a hump on the upper back (Flip 2)."""
    tw = world(tmpl.nodes)
    sw = world(src.nodes)
    pairs = joint_pairs(tmpl, src, bones, tix)
    # Only the limbs: the two rigs' spine / neck / head pivots differ in meaning (SvR's kubi sits 6.5 units below WWE '13's
    # Bip Neck), so moving that skin by the pivot offsets would push the neck into the chin. They keep a zero offset.
    names = [nname(n) for n in tmpl.nodes]
    limb = ('Thigh', 'Calf', 'Foot', 'Toe', 'Clavicle', 'UpperArm', 'Forearm', 'Hand', 'Finger', 'Wrist', 'Elbow', 'Shoulder')
    pairs = {j: s for j, s in pairs.items() if any(k in names[j] for k in limb)}
    delta = [None] * len(tmpl.nodes)
    for j, s in pairs.items():
        p = sw[s][1]
        q = tw[j][1]
        delta[j] = (q[0] - 10 * p[0], q[1] - (10 * p[1] - H), q[2] - 10 * p[2])
    for j, n in enumerate(tmpl.nodes):  # unmatched joints take their nearest matched ancestor's offset
        if delta[j] is None:
            par = struct.unpack('>i', n[48:52])[0]
            delta[j] = delta[par] if 0 <= par < j and delta[par] is not None else (0.0, 0.0, 0.0)
    for me in meshes:
        s0 = bytearray(me.s0)
        n = me.infl
        for v in range(me.vc):
            d = [0.0, 0.0, 0.0]
            wsum = 0.0
            for k in range(n):
                q = 8 * (n * v + k)
                slot = struct.unpack('<I', me.s1[q:q + 4])[0]
                w = struct.unpack('>f', me.s1[q + 4:q + 8])[0]
                if slot == 255 or slot >= me.npal or not (w > 0):
                    continue
                dj = delta[me.pal[slot] - 1]  # (palette entries are node + 1)
                for c in range(3):
                    d[c] += w * dj[c]
                wsum += w
            if wsum > 0:
                x, y, z = struct.unpack('>3f', s0[28 * v:28 * v + 12])
                struct.pack_into('>3f', s0, 28 * v, x + d[0] / wsum, y + d[1] / wsum, z + d[2] / wsum)
        me.s0 = bytes(s0)


def fit_skeleton(tmpl, src, bones, tix, H):
    """The template's skeleton (WWE '13's names, hierarchy and bone orientations, which its animations are made for) with its
    joints moved to the source superstar's own joint positions (SvR x10, shifted): a joint that is not where the skin was
    modelled around makes that skin turn about the wrong point (2026-11-30: the neck stretched in Rey's crouch, the source neck
    sits 6.5 units lower than the template's). Template joints without a source joint keep their offset to their parent."""
    tw = world(tmpl.nodes)
    sw = world(src.nodes)
    sidx = {nname(n): i for i, n in enumerate(src.nodes)}
    inv = {n: n for n in tix if n in sidx}  # same-named joints first (face): k_jaw -> d_kuchi must not move the jaw pivot
    # Joints whose pivot means the same in both rigs. Not placed: SvR's helpers (k_ / kl_ / kr_), and the root / pelvis / lower
    # spine (SvR's koshi is the lower back, 19 units above WWE '13's Bip Pelvis at hip height).
    keep = {'Bip', 'Bip Pelvis', 'Bip Spine'}
    for s, w in bones.items():
        if (not s.endswith('*') and w in tix and s in sidx and w not in keep and
                not s.startswith(('k_', 'kl_', 'kr_'))):
            inv.setdefault(w, s)
    want = []
    for i, n in enumerate(tmpl.nodes):
        name = nname(n)
        if name in inv:
            p = sw[sidx[inv[name]]][1]
            want.append([10 * p[0], 10 * p[1] - H, 10 * p[2]])
        else:
            want.append(None)
    out, new_world = [], []
    for i, n in enumerate(tmpl.nodes):
        par = struct.unpack('>i', n[48:52])[0]
        if want[i] is None:
            # keep the local offset: the joint moves with its parent
            if 0 <= par < i:
                t = struct.unpack('>3f', n[16:28])
                pr, pt = tw[par][0], new_world[par]
                wt = [sum(t[k] * pr[k][b] for k in range(3)) + pt[b] for b in range(3)]
            else:
                wt = list(tw[i][1])
            new_world.append(wt)
            out.append(n)
            continue
        new_world.append(want[i])
        if 0 <= par < i:
            pr, pt = tw[par][0], new_world[par]
            d = [want[i][k] - pt[k] for k in range(3)]
            t = [sum(d[k] * pr[b][k] for k in range(3)) for b in range(3)]  # d * transpose(parent rotation)
        else:
            t = want[i]
        nb = bytearray(n)
        struct.pack_into('>3f', nb, 16, *t)
        out.append(bytes(nb))
    return out


LAYOUT_TEXTURES = ('mf12', 'sweat_bump')  # WWE '13's shared muscle-flex / sweat bump maps: drawn for its own wrestlers' UVs


def neutral_params(meshes, textures):
    """Samplers of textures made for WWE '13's own body UV layout (muscle flex, sweat bumps) point at 'wrinkles_n' instead,
    which build09.py replaces with a flat normal map: on a converted model's UVs those bumps land anywhere (2026-11-30: blotchy,
    lumpy skin)."""
    names = [t[:16].split(b'\0')[0].decode('latin1') for t in textures]
    if 'wrinkles_n' not in names:
        return
    flat = names.index('wrinkles_n')
    bad = {i for i, n in enumerate(names) if n in LAYOUT_TEXTURES}
    for me in meshes:
        params = []
        for p in me.params:
            ts = struct.unpack('>I', p[16:20])[0]
            if ts >> 16 == 0x0F and struct.unpack('>i', p[20:24])[0] in bad:
                p = p[:20] + struct.pack('>i', flat) + p[24:]
            params.append(p)
        me.params = params


def group_list(second):
    out = []
    for e in second:
        out += [e[:16].split(b'\0')[0].decode('latin1')] * struct.unpack('>I', e[24:28])[0]
    return out


def convert(src, tmpl, bones, H=None, piece=None):
    """src: SvR model; tmpl: the WWE '13 body (its skeleton is used, for pieces too: their node names are matched to the
    owner's by name); piece: a WWE '13 piece model (hair...) whose first mesh's material every mesh takes; H: the body's y
    shift (a piece must use its body's)."""
    tnames = [nname(n) for n in tmpl.nodes]
    tix = {n: i for i, n in enumerate(tnames)}
    snames = [nname(n) for n in src.nodes]
    spar = [struct.unpack('>i', n[48:52])[0] for n in src.nodes]

    prefixes = [(k[:-1], v) for k, v in bones.items() if k.endswith('*')]  # "kami*<TAB>Bip Head": every hair bone

    def target(i):
        while i >= 0:
            n = snames[i]
            if n in bones and bones[n] in tix:
                return tix[bones[n]]
            for p, v in prefixes:
                if n.startswith(p) and v in tix:
                    return tix[v]
            if n in tix:
                return tix[n]
            i = spar[i]
        return tix.get('Bip', 0)

    node_to = [target(i) for i in range(len(snames))]
    moved = sorted({snames[i] for i in range(len(snames)) if snames[i] not in bones and snames[i] not in tix})
    groups, tgroups = group_list(src.second), group_list(tmpl.second)
    tmats = [me.material.split(b'\0')[0] for me in tmpl.meshes]

    def tmpl_mesh(group):
        if piece is not None:
            return piece.meshes[0]
        if kind(group) == 'eye' and 'eye' in tgroups:
            return tmpl.meshes[tgroups.index('eye')]
        if kind(group) == 'teeth' and 'tooth' in tgroups:
            return tmpl.meshes[tgroups.index('tooth')]
        want = b'yCh_skin' if kind(group) == 'skin' else b'yCh_gear'
        return tmpl.meshes[tmats.index(want)] if want in tmats else tmpl.meshes[0]

    if H is None:
        H = 10.0 * ymax(src) - ymax(tmpl)
    if piece is not None:
        order = [i for i in range(len(src.meshes)) if src.meshes[i].vc > 1]
    else:
        order = ([i for i, g in enumerate(groups) if kind(g) == 'eye'] +
                 [i for i, g in enumerate(groups) if kind(g) not in ('eye', 'teeth')] +
                 [i for i, g in enumerate(groups) if kind(g) == 'teeth'])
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
            # A palette entry is node number + 1 in both games (the game reads matrix palette[k] - 1, sub_82C04DF0
            # 0x82C0A038; asset_model.h palette_nodes). Read as the node itself (2026-11-30) every vertex followed the
            # joint after its own: a flap of skin pulled off the left side of the neck, the torso folded (Flip 2).
            w = node_to[min(max(s.pal[k] - 1, 0), len(node_to) - 1)] + 1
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
    neutral_params(out, tmpl.textures)
    retarget(out, tmpl, src, bones, tix, H)
    m = jboy.Model()
    m.hdr, m.nodes, m.textures, m.tail, m.meshes = tmpl.hdr, tmpl.nodes, tmpl.textures, b'', out
    m.second = []
    if piece is not None:
        e = piece.second[0] if piece.second else b'hair'.ljust(16, b'\0') + struct.pack('>IIII', 1, 0, 1, 0)
        m.second = [e[:24] + struct.pack('>I', len(out)) + e[28:32]]
        return m, H, moved
    for name, sel in (('eye', lambda g: kind(g) == 'eye'), ('body', lambda g: kind(g) not in ('eye', 'teeth')), ('tooth', lambda g: kind(g) == 'teeth')):
        n = sum(1 for i in order if sel(groups[i]))
        if n:
            m.second.append(name.encode().ljust(16, b'\0') + struct.pack('>IIII', 1, 0, n, 0))
    return m, H, moved


if __name__ == '__main__':
    # convert09.py <src> <body template> <bones tsv> <out> [--piece <WWE '13 piece template> --shift <body's y shift>]
    args = sys.argv[1:]
    opt = {}
    while '--piece' in args or '--shift' in args:
        k = next(i for i, a in enumerate(args) if a in ('--piece', '--shift'))
        opt[args[k]] = args[k + 1]
        del args[k:k + 2]
    src = jboy.read(open(args[0], 'rb').read())
    tmpl = jboy.read(open(args[1], 'rb').read())
    piece = jboy.read(open(opt['--piece'], 'rb').read()) if '--piece' in opt else None
    m, H, moved = convert(src, tmpl, load_map(args[2]), float(opt['--shift']) if '--shift' in opt else None, piece)
    sys.argv[4] = args[3]
    # the template wrestler's highlights are too strong on other hair and clothes (shine.py; chosen on the Flip 2, 2026-12-27)
    skin.set_vertices(m)  # (white vertices: five times the skin highlight)
    data, _ = shine.patch(jboy.write(m), shine.HAIR_FACTOR, shine.CLOTH_FACTOR, False)
    open(sys.argv[4], 'wb').write(data)
    print('meshes', len(m.meshes), 'vertices', sum(me.vc for me in m.meshes), 'y shift', round(H, 2), 'bytes', len(data))
    print('source bones not in the map (weights moved to parents):', len(moved), moved[:14])
    print('materials', [me.material.split(b'\0')[0].decode() for me in m.meshes])
