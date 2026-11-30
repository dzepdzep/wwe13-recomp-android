"""taunt09.py: one SvR 2009 motion -> a WWE '13 motion record (YANM, direct form), put in place of a WWE '13 motion.

  python3 taunt09.py <SvR m.pac> <SvR body JBOY> <WWE '13 body JBOY> <WWE '13 mot pac> <SvR motion id> <WWE '13 motion id>
                     <out mot pac> [--ptools DIR]

How (docs/CHARACTER_MODS.md section 9):
- svrmot09 reads the SvR keys. SvR pose: each animated node's local rotation = its bind rotation, then the motion's
  Euler rotation (row vectors: B * Rx(v0) Ry(v1) Rz(v2); two-value bones x y, one-value bones y; angles pi / 32768);
  the root position is the key's 3 floats (mm).
- Retarget: per bone the world rotation change from the SvR bind pose (D = Wbind^-1 W) is carried into WWE '13's world
  axes and put on the WWE '13 bind pose (W13 = W13bind * D'), then made local along WWE '13's own hierarchy. The two binds
  are close to the same physical pose (both Biped-like), so no per-bone offsets are needed.
- WWE '13 record: the replaced motion's own name table and event chunk (YAT2) are kept; the YANM is new: one
  track pair per Biped bone (coarse + fine byte Euler, flags 0x5000, like the game's own motions), `Bip` also a position track (flags 0x0100:
  scale, base, s16 steps) as an offset on the bind position (WWE '13's taunts store it that way). A key every frame.
"""
import math
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jboy  # noqa: E402
import svrmot09 as S  # noqa: E402
from s09 import epac, pach as s09pach  # noqa: E402

PI = math.pi
MAP = {'root': ['Bip', 'Bip Pelvis'], 'koshi': ['Bip Spine'], 'mune': ['Bip Spine1'], 'kubi': ['Bip Neck'],
       'atama': ['Bip Head']}
for _s, _S in (('l', 'L'), ('r', 'R')):
    for _a, _b in (('sakotsu', 'Clavicle'), ('ninoude', 'UpperArm'), ('kote', 'Forearm'), ('te', 'Hand'),
                   ('momo', 'Thigh'), ('sune', 'Calf'), ('ashi', 'Foot'), ('tsumasaki', 'Toe0')):
        MAP['%s_%s' % (_s, _a)] = ['Bip %s %s' % (_S, _b)]


# ---- 3x3 row-vector rotations (v_world = v_local * W, as skel.py / the JBOY node records)
def rx(a): c, s = math.cos(a), math.sin(a); return [[1, 0, 0], [0, c, s], [0, -s, c]]
def ry(a): c, s = math.cos(a), math.sin(a); return [[c, 0, -s], [0, 1, 0], [s, 0, c]]
def rz(a): c, s = math.cos(a), math.sin(a); return [[c, s, 0], [-s, c, 0], [0, 0, 1]]
def mm(A, B): return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def tr(A): return [[A[j][i] for j in range(3)] for i in range(3)]
def eul(e): return mm(mm(rx(e[0]), ry(e[1])), rz(e[2]))
def vm(v, A): return [sum(v[k] * A[k][j] for k in range(3)) for j in range(3)]


def to_euler(R):
    """Inverse of eul(): R = Rx(a) Ry(b) Rz(c) (row vectors) -> (a, b, c)."""
    b = math.asin(max(-1.0, min(1.0, -R[0][2])))
    if abs(R[0][2]) < 0.99999:
        a = math.atan2(R[1][2], R[2][2])
        c = math.atan2(R[0][1], R[0][0])
    else:  # gimbal: put it all in a
        a = math.atan2(-R[2][1], R[1][1])
        c = 0.0
    return a, b, c


def nodes_of(path):
    m = jboy.read(open(path, 'rb').read())
    out = []
    for n in m.nodes:
        out.append((n[:16].split(b'\0')[0].decode('latin1'), struct.unpack('>i', n[48:52])[0],
                    struct.unpack('>3f', n[16:28]), struct.unpack('>3f', n[32:44])))
    return out


def fk(nodes, local, root_t=None):
    W, P = [None] * len(nodes), [None] * len(nodes)
    for i, (nm, par, t, e) in enumerate(nodes):
        R = local(i)
        if par >= 0:
            W[i] = mm(R, W[par])
            P[i] = [a + b for a, b in zip(vm(t, W[par]), P[par])]
        else:
            W[i] = R
            P[i] = list(root_t if root_t is not None and nm == 'root' else t)
    return W, P


def basis(P, ix, up_a, up_b, left_a, left_b):
    """Orthonormal rows (left, up, forward) from bind joint positions."""
    def nrm(v): n = math.sqrt(sum(x * x for x in v)); return [x / n for x in v]
    up = nrm([P[ix[up_b]][j] - P[ix[up_a]][j] for j in range(3)])
    lf = [P[ix[left_a]][j] - P[ix[left_b]][j] for j in range(3)]
    d = sum(lf[j] * up[j] for j in range(3))
    lf = nrm([lf[j] - d * up[j] for j in range(3)])
    fw = [up[1] * lf[2] - up[2] * lf[1], up[2] * lf[0] - up[0] * lf[2], up[0] * lf[1] - up[1] * lf[0]]
    return [lf, up, fw]


def svr_pose(m, frame):
    """{svr node name: anim values} at a frame; A / C bones are the left side."""
    pose = {}
    for b, (bn, d) in enumerate(S.BONES):
        p, _, rest = bn.partition('_')
        key = bn if not rest else ('l_' if p in 'AC' else 'r_') + rest
        pose[key] = S.sample(m.keys[b], frame)
    return pose


def root_at(m, frame):
    k = m.root
    if not k:
        return [0.0, 0.0, 0.0]
    if frame <= k[0][0]:
        return list(k[0][1])
    for (f0, a, _), (f1, b, _) in zip(k, k[1:]):
        if f0 <= frame <= f1:
            u = (frame - f0) / (f1 - f0) if f1 > f0 else 0.0
            return [x + (y - x) * u for x, y in zip(a, b)]
    return list(k[-1][1])


def retarget(m, snodes, wnodes):
    """[(frame, {w13 bone: (ex, ey, ez)}, bip_offset xyz)] for every frame of the SvR motion."""
    six = {n[0]: i for i, n in enumerate(snodes)}
    wix = {n[0]: i for i, n in enumerate(wnodes)}
    sB, sP = fk(snodes, lambda i: eul(snodes[i][3]))
    wB, wP = fk(wnodes, lambda i: eul(wnodes[i][3]))
    Bs = basis(sP, six, 'root', 'atama', 'l_momo', 'r_momo')
    Bw = basis(wP, wix, 'Bip Pelvis', 'Bip Head', 'Bip L Thigh', 'Bip R Thigh')
    G = mm(tr(Bs), Bw)  # v_w13 = v_svr * G (rows of Bs -> rows of Bw)
    # Both worlds are axis-aligned the same way up to a turn / flip of whole axes: snap to the nearest signed permutation
    # (the joint-position basis is a few degrees off: the head sits a little forward of the pelvis, differently in each rig)
    G = [[float(round(x)) if abs(x) > 0.7 else 0.0 for x in row] for row in G]
    assert all(sum(abs(x) for x in row) == 1 for row in G), G
    Gi = tr(G)
    print('axes svr -> w13:', G)
    svr_units_cm = 10.0  # SvR bodies are in 10 cm units (thigh 4.35 vs WWE '13's 43.5); motion floats are mm
    bip = wix['Bip']
    frames = []
    for f in range(m.frames):
        pose = svr_pose(m, f)
        def slocal(i):
            nm, par, t, e = snodes[i]
            B = eul(e)
            if nm in pose:
                v = pose[nm] + [0.0] * (3 - len(pose[nm]))
                dof = len(pose[nm])
                if dof == 3:
                    A = mm(mm(rx(v[0] * PI / 32768), ry(v[1] * PI / 32768)), rz(v[2] * PI / 32768))
                elif dof == 2:
                    A = mm(rx(v[0] * PI / 32768), ry(v[1] * PI / 32768))
                else:
                    A = ry(v[0] * PI / 32768)
                return mm(B, A)
            return B
        rt = [x / 100.0 for x in root_at(m, f)]  # mm -> SvR units
        sW, sPf = fk(snodes, slocal, rt)
        target = {}
        for sn, wl in MAP.items():
            if sn not in six:
                continue
            D = mm(tr(sB[six[sn]]), sW[six[sn]])     # world-space change (row vectors)
            D13 = mm(mm(Gi, D), G)
            for wn in wl:
                target[wn] = mm(wB[wix[wn]], D13)
        # WWE '13 locals along its own hierarchy (untracked nodes keep their bind local)
        W13 = [None] * len(wnodes)
        eulers = {}
        for i, (nm, par, t, e) in enumerate(wnodes):
            pw = W13[par] if par >= 0 else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            if nm in target:
                L = mm(target[nm], tr(pw))
                eulers[nm] = to_euler(L)
                W13[i] = target[nm]
            else:
                W13[i] = mm(eul(e), pw)
        # Bip: the root position, in WWE '13 axes and cm, as an offset on the bind position (rest pose = no offset)
        p = [x * svr_units_cm - b for x, b in zip(vm(sPf[six['root']], G), wnodes[bip][2])]
        frames.append((f, eulers, p))
    return frames, wnodes[bip][2]


def node_hash(name):
    h = 0
    for c in name.encode('latin1'):
        h = ((((h << 7) & 0xFFFFFFFF) | c) ^ (h >> 25)) & 0xFFFFFFFF
    return h


def pof0(offs):
    return jboy.pof0(offs)


COARSE, FINE = PI / 128, PI / 4608  # the game's Euler4 scales (bits 14 and 12)


def coarse_fine(e):
    """Euler (row-vector eul() convention) -> (coarse bytes, fine bytes) with eul(coarse) * ... = the same rotation.
    The game multiplies the two key sets as quaternions q = q_coarse * q_fine (column vectors), i.e. row matrices
    R = R_fine * R_coarse."""
    wrap = lambda x: (x + PI) % (2 * PI) - PI
    c = [max(-128, min(127, int(round(wrap(x) / COARSE)))) for x in e]
    Rc = eul([x * COARSE for x in c])
    Rf = mm(eul(e), tr(Rc))  # R = Rf * Rc  ->  Rf = R * Rc^T
    fe = to_euler(Rf)
    f = [max(-128, min(127, int(round(x / FINE)))) for x in fe]
    return c, f


def build_yanm(frames, bones):
    """YANM chunk + its POF0 (bytes), direct form. Rotations as WWE '13's own motions store them: a coarse and a fine
    byte-Euler key set (flags 0x4000 | 0x1000; 3 s8 + u8 frame step each)."""
    # The game's own motions also carry a still track for node hash 0x1e796cf7 (name unknown, first) and for `vector`
    # (the model's root node, last: rotation + position): written the same, all zero, over the motion's length.
    extra_first, extra_last = [0x1e796cf7], ['vector']
    n = len(bones) + len(extra_first) + len(extra_last)
    tbl = 8
    sizes = [16] * len(extra_first) + [48 if b == 'Bip' else 24 for b in bones] + [40] * len(extra_last)
    data_at = tbl + sum(sizes)
    body = bytearray(data_at)
    struct.pack_into('>BBHI', body, 0, 4, 0, n, tbl)
    ptrs = [4]
    q = tbl
    keys = bytearray()
    last = frames[-1][0] - frames[0][0]

    def still(q, h, with_pos):
        nonlocal keys
        struct.pack_into('>HHI', body, q, 0x4100 if with_pos else 0x4000, 40 if with_pos else 16, h)
        ptr = data_at + len(keys)
        keys += struct.pack('>bbbB', 0, 0, 0, 0) + struct.pack('>bbbB', 0, 0, 0, min(255, last))
        struct.pack_into('>II', body, q + 8, ptr, 2)
        ptrs.append(q + 8)
        if with_pos:
            ptr = data_at + len(keys)
            keys += struct.pack('>hhhH', 0, 0, 0, 0) + struct.pack('>hhhH', 0, 0, 0, min(65535, last))
            struct.pack_into('>IIffff', body, q + 16, ptr, 2, 0.01, 0.0, 0.0, 0.0)
            ptrs.append(q + 16)

    for h in extra_first:
        still(q, h, False)
        q += 16
    for b, sz in zip(bones, sizes[len(extra_first):]):
        flags = 0x5100 if b == 'Bip' else 0x5000
        struct.pack_into('>HHI', body, q, flags, sz, node_hash(b))
        cf = [coarse_fine(eu[b]) for _, eu, _ in frames]
        steps = [0 if k == 0 else f - frames[k - 1][0] for k, (f, _, _) in enumerate(frames)]
        for slot, part in ((8, 0), (16, 1)):
            ptr = data_at + len(keys)
            for k, st in enumerate(steps):
                keys += struct.pack('>bbbB', *cf[k][part], st)
            struct.pack_into('>II', body, q + slot, ptr, len(frames))
            ptrs.append(q + slot)
        if b == 'Bip':
            pos_ptr = data_at + len(keys)
            scale = 0.01
            base = frames[0][2]
            acc = [0, 0, 0]
            for k, (f, _, p) in enumerate(frames):
                want = [int(round((p[j] - base[j]) / scale)) for j in range(3)]
                step = [max(-32768, min(32767, want[j] - acc[j])) for j in range(3)]
                acc = [acc[j] + step[j] for j in range(3)]
                keys += struct.pack('>hhhH', *step, 0 if k == 0 else f - frames[k - 1][0])
            struct.pack_into('>IIffff', body, q + 24, pos_ptr, len(frames), scale, *base)
            ptrs.append(q + 24)
        q += sz
    for b in extra_last:
        still(q, node_hash(b), True)
        q += 40
    body += keys
    while len(body) % 4:
        body.append(0)
    return b'YANM' + struct.pack('>I', len(body)) + bytes(body) + pof0(ptrs)


def build_record(base_rec, frames, bones):
    """The replaced record with its YANM (+ the POF0 after it) swapped for ours."""
    end_names, payload, name_off, first = struct.unpack_from('>4I', base_rec, 0)
    assert base_rec[first:first + 4] == b'YANM'
    ysz = struct.unpack_from('>I', base_rec, first + 4)[0]
    p = first + 8 + ysz
    assert base_rec[p:p + 4] == b'POF0'
    p += 8 + struct.unpack_from('>I', base_rec, p + 4)[0]
    rest = base_rec[p:]
    head = bytearray(base_rec[:first])
    out = head + build_yanm(frames, bones) + rest
    struct.pack_into('>I', out, 4, len(out) - first)
    return bytes(out)


def zlib_part(raw, like):
    """A ZLIB part like the game's: 'ZLIB', the same second word as `like`, packed size, size, then the stream."""
    z = zlib.compress(raw, 9)
    word = struct.unpack_from('<I', like, 4)[0] if like[:4] == b'ZLIB' else 0x1230
    return b'ZLIB' + struct.pack('<III', word, len(z), len(raw)) + z


def find_svr(mpac, mid):
    d = open(mpac, 'rb').read()
    for g, n, off, size in epac(d):
        if g.strip() != 'MOT' or not n.strip().startswith('D00'):
            continue
        for pid, blk in (s09pach(d[off:off + size]) or []):
            if blk[:4] != b'\x01\x02\x03\x05':
                continue
            for part, var, m, rec, fr in S.block_index(blk):
                if m == mid and part == 0 and rec:
                    return rec
    raise SystemExit('SvR motion %d not found' % mid)


def main(argv):
    ptools = os.path.join(HERE, '..', 'pac')
    if '--ptools' in argv:
        i = argv.index('--ptools'); ptools = argv[i + 1]; del argv[i:i + 2]
    sys.path.insert(0, ptools)
    from newmoves import pach, zmvm_index, replace_entry, compact
    from menuicons import pach_build, unpack_any
    from pactool import load
    from bpec import bpe_wrap_c

    def packed_like(raw, like):
        # The same packing as the record replaced: the game reads the even slots as BPE without looking at the tag
        # (a ZLIB part there crashed its BPE decoder, sub_82B29CA0, on entering the move-set editor).
        return bpe_wrap_c(raw) if like[:4] == b'BPE ' else zlib_part(raw, like)
    mpac, sbody, wbody, wpac, sid, wid, out = argv[:7]
    sid, wid = int(sid), int(wid)
    m = S.parse(find_svr(mpac, sid))
    if m.unknown:
        print('warning: SvR motion not fully read:', m.unknown[:3])
    frames, bip_bind = retarget(m, nodes_of(sbody), nodes_of(wbody))
    bones = ['Bip', 'Bip Pelvis', 'Bip Spine', 'Bip Spine1', 'Bip Neck', 'Bip Head'] + \
        ['Bip %s %s' % (s, b) for s in 'LR' for b in ('Clavicle', 'UpperArm', 'Forearm', 'Hand', 'Thigh', 'Calf', 'Foot', 'Toe0')]
    d = load(wpac)
    done = 0
    for g, e in list(zmvm_index(d).items()):
        banks = pach(d[e[2]:e[2] + e[3]])
        nb, mod = [], False
        for bank, bb in banks:
            if bb[:4] != b'PACH':  # (a packed bank: not one ours is in)
                nb.append((bank, bb))
                continue
            xs, bank_mod = [], False
            for x, xb in pach(bb):
                ents = pach(xb) if xb[:4] == b'PACH' else []
                if any(mid == wid for mid, _ in ents):
                    old = next(r for mid, r in ents if mid == wid)
                    # the record to build on: this slot's own (either form: we keep its names and YAT2)
                    rec = build_record(unpack_any(old), frames, bones)
                    ents = [(mid, packed_like(rec, old) if mid == wid else r) for mid, r in ents]
                    xb = pach_build(ents, align=4)
                    bank_mod = True
                    done += 1
                    print('  %s bank %d slot %d: motion %d -> %d frames, %d bytes (%s)' %
                          (g, bank, x, wid, len(frames), len(rec), old[:4].decode('latin1').strip()))
                xs.append((x, xb))
            nb.append((bank, pach_build(xs, align=4) if bank_mod else bb))
            mod = mod or bank_mod
        if mod:
            d = replace_entry(d, e, pach_build(nb, align=4))
    if not done:
        raise SystemExit('WWE 13 motion %d not found' % wid)
    open(out, 'wb').write(compact(d))
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1:])
