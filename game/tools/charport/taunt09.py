"""taunt09.py: SvR 2009 taunts -> new WWE '13 taunt moves (nothing of the game's is replaced).

Works in the move-set editor (2026-12-01, Flip 2): a new id needs, besides its motion (mot06), move database
records (m3) and move record (misc), a preview script in pac/menu/mvMot.pac (MTDA/WAZA, keyed by move id); without it
the editor's preview shows an empty ring. Not yet seen in a match. docs/CHARACTER_MODS.md section 9.

  python3 taunt09.py <SvR m.pac> <SvR body JBOY> <WWE '13 body JBOY> <WWE '13 dir with pac/mot06.pac, m3.pac, misc.pac,
                     pac/menu/mvMot.pac | mot06,m3,misc[,mvMot] paths>
                     <out dir> <SvR motion id>:<new move id>:<name> ... [--ptools DIR]
  -> <out>/pac/mot06.pac (the motions), m3.pac (move database), misc.pac (move records: name, lists),
     menu/mvMot.pac (the editor's preview scripts). New ids: free ones
     in bank 45's range (37000-37499); each new move copies a WWE '13 taunt's records (base: Christian 1, 37120).

How (docs/CHARACTER_MODS.md section 9):
- svrmot09 reads the SvR keys. SvR pose: each animated node's local rotation = the motion's
  Euler rotation (row vectors: local = (Rx Ry Rz) * B, the motion first, then the bind; over the bone's axes, svrmot09.AXES, from the game's own bone table; angles pi / 32768);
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


SVR_AXES = {('l_' if p in 'AC' else 'r_') + r if r else bn: ax for (bn, _), ax in zip(S.BONES, S.AXES)
            for p, _, r in [bn.partition('_')]}


def svr_anim(name, vals):
    """An SvR bone's animated local rotation: Rx Ry Rz (row vectors) over the bone's axes (svrmot09.AXES)."""
    A = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for v, a in zip(vals, SVR_AXES[name]):
        A = mm(A, (rx, ry, rz)[a](v * PI / 32768))
    return A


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


RATE = 2  # WWE '13 motion frames per SvR 2009 frame: SvR's keys count 2 game ticks a frame (30 fps), WWE '13's are 60 fps


def retarget(m, snodes, wnodes, anchor=(0.0, 0.0, 0.0), quiet=False):
    """[(frame, {w13 bone: (ex, ey, ez)}, bip_offset xyz)] for every frame of the SvR motion. `anchor` (mm, SvR axes) is
    taken off the root position (two-person moves: the victim's start, so both parts share WWE '13's frame)."""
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
    if not quiet:
        print('axes svr -> w13:', G)
    svr_units_cm = 10.0  # SvR bodies are in 10 cm units (thigh 4.35 vs WWE '13's 43.5); motion floats are mm
    bip = wix['Bip']
    frames = []
    for k in range(RATE * (m.frames - 1) + 1):
        f = k / float(RATE)
        pose = svr_pose(m, f)
        def slocal(i):
            nm, par, t, e = snodes[i]
            B = eul(e)
            if nm in pose:
                return mm(svr_anim(nm, pose[nm]), B)  # motion in the bone's own frame, then the bind (the game's mirror rule holds only this way)
            return B
        rt = [(x - a) / 100.0 for x, a in zip(root_at(m, f), anchor)]  # mm -> SvR units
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
        frames.append((k, eulers, p))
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


def thin(frames, bones, tol=0.004, tol_pos=0.5):
    """{bone: [frame indices to key]}: per bone, the keys linear interpolation cannot stand in for (Euler components
    within `tol` rad, Bip's position within `tol_pos` cm), steps <= 255. A key a frame makes long two-person moves too
    big: the game stopped playing a 135 KB record (its own stay under 62 KB; a 95 KB taunt played)."""
    def wrap(x):
        return (x + PI) % (2 * PI) - PI
    out = {}
    for b in bones:
        e = [list(eu[b]) for _, eu, _ in frames]
        for k in range(1, len(e)):  # unwrap so interpolation runs the short way
            e[k] = [p + wrap(c - p) for p, c in zip(e[k - 1], e[k])]
        vals = [v + (list(p) if b == 'Bip' else []) for v, (_, _, p) in zip(e, frames)]
        tols = [tol] * 3 + ([tol_pos] * 3 if b == 'Bip' else [])
        f = [k for k, _, _ in frames]
        keep, i = [0], 0
        while i < len(frames) - 1:
            j = i + 1
            while j + 1 < len(frames) and f[j + 1] - f[i] <= 255:
                cand = j + 1
                ok = True
                for m in range(i + 1, cand):
                    u = (f[m] - f[i]) / float(f[cand] - f[i])
                    if any(abs(vals[i][c] + (vals[cand][c] - vals[i][c]) * u - vals[m][c]) > tols[c] for c in range(len(tols))):
                        ok = False
                        break
                if not ok:
                    break
                j = cand
            keep.append(j)
            i = j
        out[b] = keep
    return out


BASE_NODES = (0x1e796cf7, 0x1e796cf4)  # node_hash('base_a'), node_hash('base_b')


def build_yanm(frames, bones, keep=None, role=0):
    """YANM chunk + its POF0 (bytes), direct form. Rotations as WWE '13's own motions store them: a coarse and a fine
    byte-Euler key set (flags 0x4000 | 0x1000; 3 s8 + u8 frame step each). keep: {bone: frame indices} (thin()),
    default every frame."""
    # The game's own motions also carry a still track for `base_a` (the victim's part of a move: `base_b`; first) and for `vector`
    # (the model's root node, last: rotation + position): written the same, all zero, over the motion's length.
    extra_first, extra_last = [BASE_NODES[role]], ['vector']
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
        fr = [frames[k] for k in keep[b]] if keep else frames
        cf = [coarse_fine(eu[b]) for _, eu, _ in fr]
        steps = [0 if k == 0 else f - fr[k - 1][0] for k, (f, _, _) in enumerate(fr)]
        assert max(steps) <= 255
        for slot, part in ((8, 0), (16, 1)):
            ptr = data_at + len(keys)
            for k, st in enumerate(steps):
                keys += struct.pack('>bbbB', *cf[k][part], st)
            struct.pack_into('>II', body, q + slot, ptr, len(fr))
            ptrs.append(q + slot)
        if b == 'Bip':
            pos_ptr = data_at + len(keys)
            scale = 0.01
            base = fr[0][2]
            acc = [0, 0, 0]
            for k, (f, _, p) in enumerate(fr):
                want = [int(round((p[j] - base[j]) / scale)) for j in range(3)]
                step = [max(-32768, min(32767, want[j] - acc[j])) for j in range(3)]
                acc = [acc[j] + step[j] for j in range(3)]
                keys += struct.pack('>hhhH', *step, 0 if k == 0 else f - fr[k - 1][0])
            struct.pack_into('>IIffff', body, q + 24, pos_ptr, len(fr), scale, *base)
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


def retitle(rec, old_id, new_id):
    """The record's name table carries the motion id as text (e.g. '37120'): say the new one."""
    first = struct.unpack_from('>I', rec, 12)[0]
    a, b = str(old_id).encode(), str(new_id).encode()
    assert len(a) == len(b)
    head = rec[:first].replace(a + b'\0', b + b'\0')
    return head + rec[first:]


def convert(mpac, sbody, wbody, sid):
    m = S.parse(find_svr(mpac, sid))
    if m.unknown:
        print('warning: SvR motion %d not fully read: %s' % (sid, m.unknown[:3]))
    frames, _ = retarget(m, nodes_of(sbody), nodes_of(wbody))
    return frames


BONES = ['Bip', 'Bip Pelvis', 'Bip Spine', 'Bip Spine1', 'Bip Neck', 'Bip Head'] + \
    ['Bip %s %s' % (s, b) for s in 'LR' for b in ('Clavicle', 'UpperArm', 'Forearm', 'Hand', 'Thigh', 'Calf', 'Foot', 'Toe0')]
CRLF = bytes([13, 10])
BANK, BANK_BASE = 45, 370   # taunts: ZMVM bank 45, slot pair 2 * (id // 100 - 370) (+1)


def add_taunts(src, out, items, base_id=37120, base_len=151, ptools=None):
    """Adds new taunt moves to WWE '13: items = [(new id, name, frames)]. src = {'mot06': path, 'm3': path, 'misc': path}
    (the game's files); the changed three are written to <out>/pac/. Each new move is a copy of `base_id` (a taunt: its move
    record, its move-database records, its name table and event chunk) with our motion; the base's timed events are
    moved to the same share of the new motion's length (`base_len` frames)."""
    sys.path.insert(0, ptools or os.path.join(HERE, '..', 'pac'))
    import bisect
    from newmoves import pach, zmvm_index, replace_entry, compact, prm_subs, RS, entry, waze_records, waze_id, waze_build
    import newmoves as N
    from menuicons import pach_build, unpack_any
    from pactool import load
    from bpec import bpe_wrap_c
    from bpe import bpe_wrap
    os.makedirs(os.path.join(out, 'pac'), exist_ok=True)

    # ---- motions: both slots of the id's pair, packed as the game reads them (even BPE, odd ZLIB)
    d = load(src['mot06'])
    e = zmvm_index(d)['BASE']
    nb = []
    for bank, bb in pach(d[e[2]:e[2] + e[3]]):
        if bank == BANK:
            xs = dict(pach(bb))
            bx = 2 * (base_id // 100 - BANK_BASE)
            for nid, name, frames in items:
                x0 = 2 * (nid // 100 - BANK_BASE)
                for k in (0, 1):
                    old = dict(pach(xs[bx + k]))[base_id]
                    raw = retitle(build_record(unpack_any(old), frames, BONES), base_id, nid)
                    ents = dict(pach(xs[x0 + k])) if x0 + k in xs else {}
                    assert nid not in ents, 'motion %d already there' % nid
                    ents[nid] = bpe_wrap_c(raw) if old[:4] == b'BPE ' else zlib_part(raw, old)
                    xs[x0 + k] = pach_build(sorted(ents.items()), align=4)
                print('  motion %d (%s): %d frames' % (nid, name, len(frames)))
            bb = pach_build(sorted(xs.items()), align=4)
        nb.append((bank, bb))
    d = replace_entry(d, e, pach_build(nb, align=4))
    open(os.path.join(out, 'pac/mot06.pac'), 'wb').write(compact(d))

    # ---- move database (m3 MDAT/PRM part 0): the base's records in subs 0 1 4 6 (BE) and 10 11 14 16 (LE copies),
    # sub 4's timed events (subs 5 / 15) copied with their frames scaled. Kept sorted by (id, x); the events in one
    # segment per hundred ids, a record's start counted from its segment's first event (newmoves.py).
    m3 = load(src['m3'])
    _, e, top, A = prm_subs(m3)
    A = {k: bytearray(v) for k, v in A.items()}
    lists = N.read_lists(A)
    for nid, name, frames in items:
        scale = (frames[-1][0] + 1) / float(base_len)
        for k, rs in RS.items():
            a, al = A[k], A[k + 10]
            rows = [i for i in range(0, len(a), rs) if struct.unpack_from('>H', a, i)[0] == base_id]
            assert rows, 'base %d has no sub %d record' % (base_id, k)
            for i in rows:
                rec, recl = bytearray(a[i:i + rs]), bytearray(al[i:i + rs])
                assert struct.unpack_from('<H', recl, 0)[0] == base_id
                struct.pack_into('>H', rec, 0, nid)
                struct.pack_into('<H', recl, 0, nid)
                if k == 6:  # (button windows and the like: sub 7)
                    lists[bytes(rec[:4])] = N.scaled_lists(lists[bytes(a[i:i + 4])], scale, scale)
                if k == 4:
                    R = [struct.unpack_from('>HHIHH', a, j) for j in range(0, len(a), 12)]
                    _, _, st, n, _ = struct.unpack_from('>HHIHH', a, i)
                    hb = [j for j, r in enumerate(R) if r[0] // 100 == base_id // 100]
                    at = (sum(r[3] for r in R[:hb[0]]) + st) * 4
                    ev, evl = bytearray(A[5][at:at + n * 4]), bytearray(A[15][at:at + n * 4])
                    for q in range(n):  # (u16 event, u16 frame)
                        c, f = struct.unpack_from('>HH', ev, 4 * q)
                        assert struct.unpack_from('<HH', evl, 4 * q) == (c, f)
                        f2 = min(int(round(f * scale)), frames[-1][0])
                        struct.pack_into('>HH', ev, 4 * q, c, f2)
                        struct.pack_into('<HH', evl, 4 * q, c, f2)
                keys = [bytes(a[j:j + 4]) for j in range(0, len(a), rs)]
                assert bytes(rec[:4]) not in keys, 'move %d already in the database' % nid
                pos = bisect.bisect_left(keys, bytes(rec[:4]))
                if k == 4:
                    R = [struct.unpack_from('>HHIHH', a, j) for j in range(0, len(a), 12)]
                    blk = [j for j, r in enumerate(R) if r[0] // 100 == nid // 100]
                    if blk:
                        cum, seglen = sum(r[3] for r in R[:blk[0]]), sum(R[j][3] for j in blk)
                        assert blk[0] <= pos <= blk[-1] + 1
                    else:
                        cum, seglen = sum(r[3] for r in R[:pos]), 0
                    ins = (cum + seglen) * 4
                    A[5][ins:ins] = ev
                    A[15][ins:ins] = evl
                    struct.pack_into('>IH', rec, 4, seglen, n)
                    struct.pack_into('<IH', recl, 4, seglen, n)
                a[pos * rs:pos * rs] = rec
                al[pos * rs:pos * rs] = recl
    N.write_lists(A, lists)
    N.lay_events(A)  # (the events above went in at the end of their hundred)
    p0 = pach_build([(p, bpe_wrap_c(bytes(A[p])) if len(A[p]) else bpe_wrap(b'')) for p in sorted(A)], align=16)
    parts = list(top)
    parts[0] = (0, p0)
    m3 = replace_entry(m3, e, pach_build(parts, align=4))
    open(os.path.join(out, 'pac/m3.pac'), 'wb').write(compact(m3))

    # ---- move records (misc MOVS/WAZE): the base's record with our id and name, placed by name
    misc = load(src['misc'])
    u, e = entry(misc, 'MOVS', 'WAZE')
    recs = waze_records(u)
    base = next(r for r in recs if waze_id(r) == base_id)
    have = {waze_id(r) for r in recs}
    for nid, name, frames in items:
        assert nid not in have, 'move %d already has a record' % nid
        r = bytearray(base)
        r[24:88] = name.encode('latin1')[:63].ljust(64, b'\0')
        struct.pack_into('<H', r, 152, nid)
        recs.append(bytes(r))
    misc = replace_entry(misc, e, waze_build(u, recs))
    open(os.path.join(out, 'pac/misc.pac'), 'wb').write(compact(misc))
    done = ['pac/mot06.pac', 'pac/m3.pac', 'pac/misc.pac']

    # ---- the move-set editor's preview scripts (pac/menu/mvMot.pac MTDA/WAZA): one per move id, a BPE-packed
    # PACH {0: BPE-packed text}: "frame,actor,command,args" lines (show / posi / dire / motn <id> / sdef / flag / quit).
    # Without one the editor's preview of the move shows an empty ring. Ours: the base's with its motion id swapped.
    if src.get('mvMot'):
        mv = load(src['mvMot'])
        raw, e = entry(mv, 'MTDA', 'WAZA')
        u = unpack_any(raw) if raw[:4] in (b'BPE ', b'ZLIB') else raw
        ents = dict(pach(u))
        script = dict(pach(unpack_any(ents[base_id])))[0]
        script = unpack_any(script) if script[:4] in (b'BPE ', b'ZLIB') else script
        lines = script.split(CRLF)
        qi = [i for i, ln in enumerate(lines) if ln.endswith(b',quit,')][-1]
        quit0 = int(lines[qi].split(b',')[0])
        for nid, name, frames in items:
            assert nid not in ents, 'move %d already has a preview script' % nid
            ls = [ln.replace(b'motn,%d,' % base_id, b'motn,%d,' % nid) for ln in lines]
            q = max(quit0, frames[-1][0] + 1 + quit0 - base_len)  # (as long after the motion's end as the base's)
            ls[qi] = b'%d' % q + ls[qi][len(b'%d' % quit0):]
            ents[nid] = bpe_wrap_c(pach_build([(0, bpe_wrap_c(CRLF.join(ls)))], align=4))
        blob = pach_build(sorted(ents.items()), align=4)
        mv = replace_entry(mv, e, bpe_wrap_c(blob) if raw[:4] == b'BPE ' else blob)
        os.makedirs(os.path.join(out, 'pac/menu'), exist_ok=True)
        open(os.path.join(out, 'pac/menu/mvMot.pac'), 'wb').write(compact(mv))
        done.append('pac/menu/mvMot.pac')
    return done


def used_ids(src, ptools=None):
    """Move ids WWE '13 already has (bank 45 motions, move database, move records): new ones must avoid them."""
    sys.path.insert(0, ptools or os.path.join(HERE, '..', 'pac'))
    from newmoves import pach, zmvm_index, prm_subs, entry, waze_records, waze_id
    from pactool import load
    used = set()
    d = load(src['mot06'])
    for g, e in zmvm_index(d).items():
        for bank, bb in pach(d[e[2]:e[2] + e[3]]):
            if bank == BANK:
                for x, xb in pach(bb):
                    used.update(m for m, _ in pach(xb))
    A = prm_subs(load(src['m3']))[3]
    used.update(struct.unpack_from('>H', A[0], i)[0] for i in range(0, len(A[0]), 40))
    used.update(waze_id(r) for r in waze_records(entry(load(src['misc']), 'MOVS', 'WAZE')[0]))
    return used


def main(argv):
    """taunt09.py <SvR m.pac> <SvR body JBOY> <WWE '13 body JBOY> <WWE '13 dir | mot06.pac,m3.pac,misc.pac> <out dir>
    <svr id>:<new id | auto>:<name> ...   Prints "taunt <svr id> <new id>" per move."""
    ptools = None
    if '--ptools' in argv:
        i = argv.index('--ptools')
        ptools = argv[i + 1]
        del argv[i:i + 2]
    mpac, sbody, wbody, game, out = argv[:5]
    if ',' in game:
        src = dict(zip(('mot06', 'm3', 'misc', 'mvMot'), game.split(',')))
    else:
        src = {k: os.path.join(game, 'pac', k + '.pac') for k in ('mot06', 'm3', 'misc')}
        src['mvMot'] = os.path.join(game, 'pac', 'menu', 'mvMot.pac')
    if not os.path.exists(src.get('mvMot') or ''):
        print('warning: no pac/menu/mvMot.pac: the editor will not preview the new moves')
        src.pop('mvMot', None)
    used = used_ids(src, ptools)
    nxt = 37420
    items = []
    for spec in argv[5:]:
        sid, nid, name = spec.split(':', 2)
        if nid == 'auto':
            while nxt in used:
                nxt += 1
            nid = nxt
        used.add(int(nid))
        items.append((int(nid), name, convert(mpac, sbody, wbody, int(sid))))
        print('taunt %s %d' % (sid, int(nid)))
    for f in add_taunts(src, out, items, ptools=ptools):
        print('wrote', os.path.join(out, f))


if __name__ == '__main__':
    main(sys.argv[1:])
