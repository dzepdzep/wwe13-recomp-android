#!/usr/bin/env python3
"""matchfix.py <mod folder> <out folder> [--base <the game's pac folder>[,<folder>...]]

Makes a mod's new moves (moves09.py, moves.txt) and taunts (taunt09.py, 37420-37499) fit to be played in a match. Works
on the mod's own pacs (no SvR files); charport.py runs it after taunt09 / moves09. <out folder> gets only the changed files,
laid out like the mod's. Running it again on its own output changes nothing more. Reads the mod folder, never writes to it
unless it is also the out folder.

How a match plays a motion (read in the recompiled code, 2026-12-28). A move id has a pair of records in each motion bank:
- the even slot's (BPE) goes into a 35,840-byte buffer at once and starts the move (sub_8235CD98; unpacked with no check of
  the size: a bigger one overwrites what follows it);
- the odd slot's (ZLIB) is read in the background, and when it is there the running motion goes on with it
  (sub_823845D8): same frame number, other record. Its buffer is 133,120 bytes.
So both have to be the same motion with the same events; in the game's files they always are. Made before 2026-12-28:
1. moves: the even slot held the base's motion, with the base's length -> the wrestlers began one move and jumped into
   another, of another length, halfway;
2. moves: the two wrestlers' motions had different lengths (never in the game's two-person moves), each one's events scaled to
   its own length -> the shorter one ended while the other still waited;
3. taunts: only in mot06 (the editor's), not in the three groups a match reads; both records full size (23-95 KB); the end
   event left at the base's frame 151.
Now: one length per phase (the shorter motion holds its last pose), the events of the base scaled to it, in the records, the
move database (PRM sub 4) and the grapple windows (SMB); the even slot = the same motion with coarse keys only (what
WWE '13's own even records are), a few KB; taunts wherever their base (Christian 1, 37120) is;
the victim's part has the node `base_b` like all of the game's own (it had the attacker's, `base_a`).
"""
import os
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'pac')]
import moves09 as M  # noqa: E402
import taunt09 as T  # noqa: E402
import newmoves as N  # noqa: E402
from bpe import bpe_wrap  # noqa: E402
from bpec import bpe_wrap_c  # noqa: E402
from menuicons import pach_build, unpack_any  # noqa: E402
from pactool import load  # noqa: E402

EVEN_SLOT, ODD_SLOT = 35840, 133120  # a match's motion buffers (sub_8235B7E0, sub_825157D0)
MAX_EVEN, MAX_ODD = 20 * 1024, 48 * 1024  # ours stay well under
# SvR pins whose base is no pin: the pin hold (move id 1300-1315: phases for the count and the kick-out) that goes on after them,
# as in the game's own one-phase pins (50369-50374). SvR 7553, Sunset Flip Pin 1: the hold of Sunset Flip Powerbomb 1.
PIN_LIKE, PINS = 50371, {7553: 1301}
TAUNT_BASE, TAUNTS = 37120, range(37420, 37500)
MOTS = ['mot%02d' % i for i in range(9)]


# ---- direct-form motions as key lists: [{flags, hash, rots: [[[x, y, z, step], ...], ...], pos: None or [scale, base, keys]}]
def read_yanm(y):
    b = y[8:]
    kind, form, n, q = struct.unpack_from('>BBHI', b, 0)
    if kind != 4 or form != 0:
        raise ValueError('not a direct-form motion')
    out = []
    for _ in range(n):
        fl, size, h = struct.unpack_from('>HHI', b, q)
        if fl & ~0x5100:
            raise ValueError('track flags %04x' % fl)
        at, rots, pos = q + 8, [], None
        for bit in (0x4000, 0x1000):
            if fl & bit:
                ptr, cnt = struct.unpack_from('>II', b, at)
                rots.append([list(struct.unpack_from('>bbbB', b, ptr + 4 * i)) for i in range(cnt)])
                at += 8
        if fl & 0x0100:
            ptr, cnt, sc, bx, by, bz = struct.unpack_from('>IIffff', b, at)
            pos = [sc, (bx, by, bz), [list(struct.unpack_from('>hhhH', b, ptr + 8 * i)) for i in range(cnt)]]
        out.append(dict(flags=fl, hash=h, rots=rots, pos=pos))
        q += size
    return out


def write_yanm(tracks):
    """-> YANM chunk + its POF0."""
    sizes = [8 + 8 * len(t['rots']) + (24 if t['pos'] else 0) for t in tracks]
    at = 8 + sum(sizes)
    body, keys, ptrs, q = bytearray(at), bytearray(), [4], 8
    struct.pack_into('>BBHI', body, 0, 4, 0, len(tracks), 8)
    for t, size in zip(tracks, sizes):
        struct.pack_into('>HHI', body, q, t['flags'], size, t['hash'])
        p = q + 8
        for r in t['rots']:
            struct.pack_into('>II', body, p, at + len(keys), len(r))
            ptrs.append(p)
            keys += b''.join(struct.pack('>bbbB', *k) for k in r)
            p += 8
        if t['pos']:
            sc, base, ks = t['pos']
            struct.pack_into('>IIffff', body, p, at + len(keys), len(ks), sc, *base)
            ptrs.append(p)
            keys += b''.join(struct.pack('>hhhH', *k) for k in ks)
        q += size
    body += keys
    body += bytes(-len(body) % 4)
    return b'YANM' + struct.pack('>I', len(body)) + bytes(body) + T.pof0(ptrs)


def length(tracks):
    """Frames of a motion (its longest track)."""
    return 1 + max(max([sum(k[3] for k in r) for r in t['rots']] + ([sum(k[3] for k in t['pos'][2])] if t['pos'] else [0]))
                   for t in tracks)


def hold(tracks, n):
    """The motion made n frames long: every moving track holds its last key."""
    for t in tracks:
        for r in t['rots']:
            left = n - 1 - sum(k[3] for k in r)
            while left > 0:
                r.append(r[-1][:3] + [min(255, left)])
                left -= r[-1][3]
        if t['pos']:
            left = n - 1 - sum(k[3] for k in t['pos'][2])
            if left > 0:
                t['pos'][2].append([0, 0, 0, left])  # (position keys are steps from the one before)
    return tracks


def times(keys):
    out, f = [], 0
    for k in keys:
        f += k[3]
        out.append(f)
    return out


def fewer(ts, vals, tols, step):
    """Indices of the keys linear interpolation cannot stand in for."""
    keep, i, last = [0], 0, len(ts) - 1
    while i < last:
        j = i + 1
        while j < last and ts[j + 1] - ts[i] <= step:
            c = j + 1
            span = float(ts[c] - ts[i]) or 1.0
            if any(abs(vals[i][a] + (vals[c][a] - vals[i][a]) * ((ts[m] - ts[i]) / span) - vals[m][a]) > tols[a]
                   for m in range(i + 1, c) for a in range(len(tols))):
                break
            j = c
        keep.append(j)
        i = j
    return keep


def turns(t):
    """A track's rotation per key as Euler angles, unwrapped (coarse set, with the fine one applied)."""
    out = []
    for i, k in enumerate(t['rots'][0]):
        e = [x * T.COARSE for x in k[:3]]
        if len(t['rots']) > 1:
            e = T.to_euler(T.mm(T.eul([x * T.FINE for x in t['rots'][1][i][:3]]), T.eul(e)))
        if out:
            e = [p + (x - p + T.PI) % (2 * T.PI) - T.PI for p, x in zip(out[-1], e)]
        out.append(e)
    return out


def restep(keys, ts, keep):
    return [keys[i][:3] + [ts[i] - ts[keep[a - 1]] if a else 0] for a, i in enumerate(keep)]


def lighter(tracks, tol, tol_pos, coarse):
    """The motion with fewer keys; coarse: one key set a bone (the form of WWE '13's own even records)."""
    out = []
    for t in tracks:
        n = dict(t, rots=[list(r) for r in t['rots']])
        ts = times(t['rots'][0])
        if len(ts) > 2:
            if any(times(r) != ts for r in t['rots']):
                raise ValueError('a bone\'s two key sets have different times')
            e = turns(t)
            keep = fewer(ts, e, [tol] * 3, 255)
            if coarse:
                wrap = lambda x: (x + T.PI) % (2 * T.PI) - T.PI  # noqa: E731
                n['rots'] = [restep([[max(-128, min(127, int(round(wrap(x) / T.COARSE)))) for x in v] for v in e], ts, keep)]
            else:
                n['rots'] = [restep(r, ts, keep) for r in t['rots']]
        if coarse:
            n['rots'] = n['rots'][:1]
            n['flags'] = t['flags'] & ~0x1000
        if t['pos'] and len(t['pos'][2]) > 2 and t['pos'][0]:
            sc, base, ks = t['pos']
            ts, at, vals = times(ks), [0, 0, 0], []
            for k in ks:
                at = [a + b for a, b in zip(at, k)]
                vals.append(at)
            keep = fewer(ts, vals, [tol_pos / sc] * 3, 65535)
            new, was = [], [0, 0, 0]
            for a, i in enumerate(keep):
                d = [x - y for x, y in zip(vals[i], was)]
                if max(map(abs, d)) > 32767:
                    raise ValueError('position step')
                new.append(d + [ts[i] - ts[keep[a - 1]] if a else 0])
                was = vals[i]
            n['pos'] = [sc, base, new]
        out.append(n)
    return out


# ---- records
def fix_pair(odd, base, base_even, pairs):
    """A new move's records out of its odd one and its base's two -> (even, odd, {part name: (base frames, frames)})."""
    head, parts = M.split_record(odd)
    bparts, beven = (dict(M.split_record(r)[1]) for r in (base, base_even))
    got, phase = {}, {}
    for nm, p in parts:
        ch = M.part_chunks(p)
        if ch[0][1] == M.part_chunks(bparts[nm])[0][1]:  # (SvR had nothing for this part: the base's own, left as it is)
            got[nm] = (None, ch, 0)
        else:
            tr = read_yanm(ch[0][1])
            if pairs and nm[4:] == '0001':  # (before 2026-12-28 the victim's part had the attacker's base node)
                for t in tr:
                    if t['hash'] == T.BASE_NODES[0]:
                        t['hash'] = T.BASE_NODES[1]
            got[nm] = (tr, ch, length(tr))
        if pairs and got[nm][0]:
            phase[nm[:4]] = max(phase.get(nm[:4], 0), got[nm][2])
    lens = {}
    for nm, (tr, ch, n) in got.items():
        if tr:
            lens[nm] = (M.yanm_len(M.part_chunks(bparts[nm])[0][1]), phase.get(nm[:4], n))
            hold(tr, lens[nm][1])

    final = {nm: tr for nm, (tr, ch, _) in got.items()}
    dense = any(len(t['rots'][0]) > 0.9 * length(tr) > 9 for tr in final.values() if tr for t in tr[1:-1])

    def build(coarse, tol):  # (reads `final` when called)
        out = []
        for nm, p in parts:
            tr = final[nm]
            if not tr:
                out.append((nm, beven[nm] if coarse else p))
                continue
            bch = M.part_chunks(bparts[nm])
            rest = b''.join(M.yat2_rescale(c, *lens[nm]) if t == b'YAT2' else c for t, c in bch[2:])
            t2 = tr if tol is None else lighter(tr, tol, tol * 125, coarse)
            made[nm] = t2
            out.append((nm, write_yanm(t2) + rest))
        return M.join_record(head, out)

    made = {}
    for tol in (() if dense else (None,)) + (0.004, 0.006, 0.01, 0.016, 0.025):  # (a taunt has a key a frame)
        o = build(False, tol)
        if len(o) <= MAX_ODD:
            break
    final = dict(final, **made)  # (the even one is made from what is in the odd one)
    for tol in (0.012, 0.02, 0.03, 0.045, 0.06):
        e = build(True, tol)
        if len(e) <= MAX_EVEN:
            break
    if len(o) >= ODD_SLOT or len(e) >= EVEN_SLOT:
        raise ValueError('too big: %d / %d' % (len(e), len(o)))
    return e, o, lens


def banks(d):
    """[(directory entry, [(bank, {slot: {id: record}})])] of a pac's motion groups."""
    out = []
    for e in M.motion_index(N, d).values():
        out.append((e, [(b, bb) for b, bb in N.pach(d[e[2]:e[2] + e[3]])]))
    return out


def main(argv):
    src = {}
    if '--base' in argv:
        i = argv.index('--base')
        src['base'] = argv[i + 1].split(',')
        del argv[i:i + 2]
    if len(argv) != 2:
        raise SystemExit(__doc__)
    mod, out = argv
    dirs = [os.path.join(mod, 'pac')] + src.get('base', [])

    def path(rel):
        return next((p for p in (os.path.join(d, rel) for d in dirs) if os.path.exists(p)), None)
    moves, pins = {}, {}
    mt = os.path.join(mod, 'moves.txt')
    if os.path.exists(mt):
        for ln in open(mt, encoding='latin1'):
            f = ln.split('#')[0].split()
            if len(f) == 2:
                moves[int(f[0])] = int(f[1])
                sid = ln.rpartition('(SvR ')[2].split(')')[0]
                if sid.isdigit() and int(sid) in PINS:
                    pins[int(f[0])] = PINS[int(sid)]

    # ---- the records to start from: every new id's and every base's odd one
    pacs = {f: load(path(f + '.pac')) for f in MOTS if path(f + '.pac')}
    if 'mot06' not in pacs:
        raise SystemExit('no pac/mot06.pac in ' + mod)
    want = set(moves) | set(moves.values()) | {TAUNT_BASE}
    odd, even = {}, {}
    for f, d in pacs.items():
        for e, bs in banks(d):
            for b, bb in bs:
                for x, xb in N.pach(bb):
                    kind = odd if x % 2 else even
                    for m, r in N.pach(xb):
                        if (m in want or m in TAUNTS) and m not in kind:
                            kind[m] = unpack_any(r)
    taunts = []
    marks = [T.node_hash(b) for b in T.BONES]
    for m in sorted(m for m in odd if m in TAUNTS and m not in moves):
        try:  # (the game's own ids in this range, e.g. 37450 and 37475, have other tracks than taunt09's)
            tr = read_yanm(M.part_chunks(M.split_record(odd[m])[1][0][1])[0][1])
            if [t['hash'] for t in tr[1:-1]] == marks:
                taunts.append(m)
        except ValueError:
            pass
    new, lens = {}, {}
    for m, b in sorted(moves.items()) + [(t, TAUNT_BASE) for t in taunts]:
        if m not in odd or b not in odd:
            print('%d: no motion of it%s found, left alone' % (m, '' if m not in odd else "s base %d" % b))
            continue
        e, o, lens[m] = fix_pair(odd[m], odd[b], even[b], m in moves)
        new[m] = (bpe_wrap_c(e), o, b)
        print('%d on %d: %s; %d / %d bytes' % (m, b, ', '.join('%s %d -> %d frames' % (k, x, y) for k, (x, y) in
                                                              sorted(lens[m].items())), len(e), len(o)))

    # ---- into every bank their base is in
    os.makedirs(os.path.join(out, 'pac'), exist_ok=True)
    done = []
    packed = {}
    for f in sorted(pacs):
        d, count = pacs[f], 0
        for e, bs in banks(d):
            nb, touched = [], False
            for b, bb in bs:
                xs = {x: dict(N.pach(xb)) for x, xb in N.pach(bb)}
                put = False
                for m, (ev, od, base) in new.items():
                    for x in [x for x in xs if base in xs[x]]:
                        at = x + 2 * (m // 100 - base // 100)
                        old = xs[x][base]
                        if x % 2 == 0 and old[:4] != b'BPE ' or x % 2 and old[:4] != b'ZLIB':
                            raise SystemExit('%s: record of %d in slot %d is %r' % (f, base, x, old[:4]))
                        if x % 2 and m not in packed:
                            packed[m] = T.zlib_part(od, old)
                        rec = packed[m] if x % 2 else ev
                        if xs.setdefault(at, {}).get(m) != rec:
                            xs[at][m] = rec
                            put = True
                            count += 1
                if put:
                    bb = pach_build([(x, pach_build(sorted(v.items()), align=4)) for x, v in sorted(xs.items())], align=4)
                    touched = True
                nb.append((b, bb))
            if touched:
                d = N.replace_entry(d, e, pach_build(nb, align=4))
        if count:
            open(os.path.join(out, 'pac', f + '.pac'), 'wb').write(N.compact(d))
            print('%s: %d records' % (f, count))
            done.append('pac/%s.pac' % f)
        pacs[f] = None

    # ---- move database: the timed events (PRM sub 4 / 5) and grapple windows (SMB), from the base's again
    m3 = load(path('m3.pac'))
    _, pe, top, A = N.prm_subs(m3)
    A = {k: bytearray(v) for k, v in A.items()}
    R = [struct.unpack_from('>HHIHH', A[4], j) for j in range(0, len(A[4]), 12)]
    first, cum = {}, 0
    for r in R:  # (a record's start counts from its hundred's first event)
        first.setdefault(r[0] // 100, cum)
        cum += r[3]
    rows = {(r[0], r[1]): r for r in R}
    changed = 0
    for m, (_, _, base) in new.items():
        for (i, ph), r in rows.items():
            br = rows.get((base, ph))
            nm = '%04d%04d' % (ph >> 8, ph & 0xff)
            if i != m or not br or nm not in lens[m]:
                continue
            if br[3] != r[3]:
                raise SystemExit('move database: %d has %d events, its base %d %d' % (m, r[3], base, br[3]))
            b0, b1 = lens[m][nm]
            to, fr = (first[m // 100] + r[2]) * 4, (first[base // 100] + br[2]) * 4
            for q in range(r[3]):
                c, f = struct.unpack_from('>HH', A[5], fr + 4 * q)
                f2 = min(int(round(f * b1 / float(b0))), b1 - 1) if f < 0xffff else f
                if struct.unpack_from('>HH', A[5], to + 4 * q) != (c, f2):
                    struct.pack_into('>HH', A[5], to + 4 * q, c, f2)
                    struct.pack_into('<HH', A[15], to + 4 * q, c, f2)
                    changed += 1
    # sub 0 (40 bytes a phase and role): the pins' ending, and a frame of the motion at +36 (0x7fff: none) that the base has
    # inside its own length but a shorter new motion never reaches (Pin With Bridge: 400 of 65)
    at0 = {struct.unpack_from('>HH', A[0], i): i for i in range(0, len(A[0]), 40)}
    for m in new:
        for role in (0, 1):
            i = at0.get((m, role))
            if i is None:
                continue
            r, rl = bytearray(A[0][i:i + 40]), bytearray(A[10][i:i + 40])
            b0, b1 = lens[m].get('0000%04d' % role, (1, 1))
            f = struct.unpack_from('>H', r, 36)[0]
            if m in pins:
                j = at0[PIN_LIKE, role]
                f = f if role == 0 and r[26] != 0x0b else None  # (None: done before, or the victim's)
                keep = f if f is not None else struct.unpack_from('>H', r, 36)[0]
                r[5:], rl[5:] = A[0][j + 5:j + 40], A[10][j + 5:j + 40]
                nxt = m if role else pins[m]
                struct.pack_into('>H', r, 20, nxt)
                struct.pack_into('<H', rl, 20, nxt)
                f = int(round(f * b1 / float(b0))) if f is not None else keep
            elif b1 <= f < 0x7fff:
                f = int(round(f * b1 / float(b0)))
            struct.pack_into('>H', r, 36, f)
            struct.pack_into('<H', rl, 36, f)
            if r != A[0][i:i + 40] or rl != A[10][i:i + 40]:
                A[0][i:i + 40], A[10][i:i + 40] = r, rl
                changed += 1
                print('%d role %d: %s' % (m, role, 'ends in the pin hold %d' % pins[m] if m in pins else 'its frame now %d' % f))
    parts = list(top)
    for i, (p, u) in enumerate(parts):
        if p != 5 or u[:4] != b'SMB\0':
            continue
        u = bytearray(u)
        at = {}
        for q in range(8 + 20, len(u) - 19, 20):
            at.setdefault(struct.unpack_from('<I', u, q)[0], []).append(q)
        for m, (_, _, base) in new.items():
            for key, qs in at.items():
                if key & 0xffff != m:
                    continue
                bq = at.get((key & 0xffff0000) | base, [])
                nm = '%04d0000' % (key >> 16)
                nm = nm if nm in lens[m] else '00000000'
                if len(bq) != len(qs) or nm not in lens[m]:
                    continue
                b0, b1 = lens[m][nm]
                for q, b in zip(qs, bq):
                    w = [min(int(round(x * b1 / float(b0))), b1 - 1) for x in struct.unpack_from('<HH', u, b + 4)]
                    if list(struct.unpack_from('<HH', u, q + 4)) != w:
                        struct.pack_into('<HH', u, q + 4, *w)
                        changed += 1
        parts[i] = (p, bytes(u))
    lists = N.read_lists(A, new)
    for i in range(0, len(A[6]), 32):
        k = bytes(A[6][i:i + 4])
        m = struct.unpack_from('>H', k)[0]
        if m in new and k not in lists:  # (a file made before 2026-12-28: the new moves' lists were left out)
            def by(role):
                b0, b1 = lens[m].get('%04d%04d' % (k[2], role), (1, 1))
                return b1 / float(b0)
            lists[k] = N.scaled_lists(lists[struct.pack('>H', new[m][2]) + k[2:]], by(k[3]), by(0))
    if N.write_lists(A, lists):
        print('move database: the new moves\' start frames and button windows put in')
        changed += 1
    moved = N.lay_events(A)  # (files made before 2026-12-28 had the new moves' events where the game does not look)
    if moved:
        print('move database: the timed events put in the order the game reads them in')
    if changed or moved:
        parts[0] = (0, pach_build([(p, bpe_wrap_c(bytes(A[p])) if len(A[p]) else bpe_wrap(b'')) for p in sorted(A)], align=16))
        m3 = N.replace_entry(m3, pe, pach_build(parts, align=4))
        open(os.path.join(out, 'pac', 'm3.pac'), 'wb').write(N.compact(m3))
        done.append('pac/m3.pac')
    print('move database: %d values' % changed)

    # ---- the file list (when the mod has one; charport writes it later)
    if done:
        import plist
        pacs_out = list(done)
        for s in ('', '_4x3'):
            de, ar = (os.path.join(mod, 'plist360%s.%s' % (s, x)) for x in ('def', 'arc'))
            if os.path.exists(de) and os.path.exists(ar):
                de2, ar2 = (os.path.join(out, os.path.basename(p)) for p in (de, ar))
                for a, b in ((de, de2), (ar, ar2)):
                    if os.path.abspath(a) != os.path.abspath(b):
                        shutil.copy(a, b)
                for f in pacs_out:
                    plist.replace(de2, ar2, f.replace('/', '\\'), os.path.join(out, f), ar2)
                done += ['plist360%s.arc' % s]
    for f in done:
        print('wrote', f)
    return done


if __name__ == '__main__':
    main(sys.argv[1:])
