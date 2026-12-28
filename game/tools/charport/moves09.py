"""moves09.py: SvR 2009 moves -> new WWE '13 moves (nothing of the game's is replaced), one- and two-person.

Each new move is a copy of a WWE '13 move (the base: the nearest move WWE '13 has, e.g. Arm Drag 1 for SvR's Arm Drag
Leg Drop) under a new id in the base's hundred, with SvR's motions in place of the base's:
- motion record (mot06/07/08 ZMVM, every group and bank the base is in, the id's slot pair): the odd ("direct") slot:
  the base's record with each (phase, role) motion SvR has replaced (SvR variant = WWE '13 phase, SvR part = role:
  0 attacker, 1 victim; a (phase, role) SvR lacks keeps the base's motion); the even slot: the base's own record there,
  retitled. matchfix.py then replaces it by a small copy of the converted motion and makes both roles equally long: without
  that step matches change from the base's motion to SvR's halfway.
- move database (m3 PRM part 0, subs 0 1 4 6 + LE copies): the base's rows (all phases, roles) under the new id, the
  timed events (sub 5) scaled to the new motion's length.
- move record (misc WAZE): the base's, with the name and id. Preview script (menu/mvMot.pac MTDA/WAZA): the base's.

  python3 moves09.py <SvR m.pac> <SvR body JBOY> <WWE '13 body JBOY> <WWE '13 pac dir: mot06/07/08.pac, m3.pac,
                     misc.pac, menu/mvMot.pac> <out dir> <SvR id>:<base id>[/<base id>...]:<new id | auto>:<name> ... [--ptools DIR]
  -> <out>/pac/... (the changed pacs); prints per move "move <SvR id> <new id> <base id>" (the first base SvR's motion
  fits: its parts, the wrestlers' start distance) or "skip <SvR id>: <name> - <why>".

Two-person motions: WWE '13 stores each phase's parts in one frame with the victim at the origin at frame 0 and the
attacker in front of it (-z); SvR's root positions are in one frame too: the victim's start is taken off both parts.
Record layout (docs/CHARACTER_MODS.md section 9): header (u32 names end, u32 payload size, u32 0x20, u32 first part),
u32 part count at 0x48, the move id as text at 0x4c, then 40-byte part entries from 0x70 (name "PPPPRRRR" = phase, role at +4;
u32 offset of the part from the first at +36); each part = YANM + POF0 + YAT2 (events) + POF0, 32-aligned.
"""
import bisect
import collections
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import svrmot09 as S  # noqa: E402
import taunt09 as T  # noqa: E402
from s09 import epac, pach as s09pach  # noqa: E402

# Every pac with motion groups: one move's record sits in several groups, each loaded in its own context (Arm Drag 1:
# mot00 ZMOT/CA01, mot03 ZMBS/CA01, mot05 CAV/MOT5 - the move-set editor's preview -, mot07 ZMVM/APR1, mot08 ZMVM/SPE1
# and ABL1). A new move goes into each group its base is in.
MOTS = tuple(os.environ.get('MOVES09_PACS', 'mot00,mot01,mot02,mot03,mot04,mot05,mot06,mot07,mot08').split(','))
MOTION_GROUPS = ('ZMVM', 'ZMOT', 'ZMBS', 'CAV')


def motion_index(N, d):
    """{(group, entry): directory entry} of a pac's motion groups (PACH bank > PACH slot > PACH move id > record)."""
    return {(e[0], e[1]): e for e in N.epk8_entries(d) if e[0] in MOTION_GROUPS}


def svr_motions(mpac):
    """{svr move id: {(variant, part): record}} (parts 0 / 1 only), from m.pac MOT D00-D02."""
    d = open(mpac, 'rb').read()
    out = collections.defaultdict(dict)
    for g, n, off, size in epac(d):
        if g.strip() != 'MOT' or not n.strip().startswith('D0'):
            continue
        for pid, blk in (s09pach(d[off:off + size]) or []):
            if blk[:4] != b'\x01\x02\x03\x05':
                continue
            for part, var, m, rec, fr in S.block_index(blk):
                if part in (0, 1) and rec:
                    out[m].setdefault((var, part), rec)
    return out


# ---- WWE '13 motion records
def split_record(r):
    """-> (header bytes, [(name, part bytes)]) of an unpacked record."""
    first = struct.unpack_from('>I', r, 12)[0]
    n = struct.unpack_from('>I', r, 0x48)[0]
    ents = []
    for k in range(n):
        e = 0x70 + 40 * k
        ents.append((r[e + 4:e + 12].decode('latin1'), struct.unpack_from('>I', r, e + 36)[0]))
    parts = []
    for k, (nm, off) in enumerate(ents):
        end = ents[k + 1][1] if k + 1 < n else len(r) - first
        parts.append((nm, r[first + off:first + end]))
    return r[:first], parts


def join_record(head, parts):
    head = bytearray(head)
    first = len(head)
    body = bytearray()
    for k, (nm, p) in enumerate(parts):
        while len(body) % 32:
            body.append(0)
        struct.pack_into('>I', head, 0x70 + 40 * k + 36, len(body))
        body += p
    while (first + len(body)) % 32:
        body.append(0)
    struct.pack_into('>I', head, 4, len(body))
    return bytes(head + body)


def part_chunks(p):
    """part bytes -> [(tag, chunk bytes incl. its 8-byte head)] (zero padding dropped)."""
    out, q = [], 0
    while q + 8 <= len(p):
        if p[q:q + 4] == b'\0\0\0\0':
            q += 4
            continue
        sz = struct.unpack_from('>I', p, q + 4)[0]
        out.append((p[q:q + 4], p[q:q + 8 + sz]))
        q += 8 + sz
    return out


def yanm_len(y):
    """Frames of a direct-form YANM chunk (incl. head): the longest track."""
    b = y[8:]
    kind, form, n, tbl = struct.unpack_from('>BBHI', b, 0)
    best, q = 0, tbl
    for _ in range(n):
        fl, tsz, h = struct.unpack_from('>HHI', b, q)
        nrot = bin(fl & 0xf000).count('1')
        for k in range(nrot):
            ptr, cnt = struct.unpack_from('>II', b, q + 8 + 8 * k)
            best = max(best, sum(b[ptr + 4 * i + 3] for i in range(cnt)))
        if fl & 0x0100:
            ptr, cnt = struct.unpack_from('>II', b, q + 8 + 8 * nrot)
            best = max(best, sum(struct.unpack_from('>H', b, ptr + 8 * i + 6)[0] for i in range(cnt)))
        q += tsz
    return best + 1


def bip_start(y):
    """The Bip position track's first value (x, y, z) of a direct-form YANM chunk, or None."""
    b = y[8:]
    kind, form, n, tbl = struct.unpack_from('>BBHI', b, 0)
    q = tbl
    for _ in range(n):
        fl, tsz, h = struct.unpack_from('>HHI', b, q)
        if h == T.node_hash('Bip') and fl & 0x0100:
            nrot = bin(fl & 0xf000).count('1')
            ptr, cnt, sc, bx, by, bz = struct.unpack_from('>IIffff', b, q + 8 + 8 * nrot)
            s = struct.unpack_from('>hhh', b, ptr)
            return [bx + s[0] * sc, by + s[1] * sc, bz + s[2] * sc]
        q += tsz
    return None


def turn180(frames, bind):
    """The whole motion turned half round about the vertical (y): Bip's rotation and its position (an offset on bind)."""
    R = T.ry(T.PI)
    out = []
    for k, eu, p in frames:
        eu = dict(eu)
        eu['Bip'] = T.to_euler(T.mm(T.eul(eu['Bip']), R))
        pos = T.vm([a + b for a, b in zip(p, bind)], R)
        out.append((k, eu, [a - b for a, b in zip(pos, bind)]))
    return out


MAX_RECORD = 96 * 1024  # unpacked: a 95 KB taunt played, a 135 KB grapple did not (WWE '13's own: under 62 KB / 168 KB)
PAIR_GAP = 150.0  # cm between the two parts' frame origins in SvR (fitted on moves WWE '13 kept from SvR: 0 +- 3)


def convert_move(svr, sbody, wbody, base_parts):
    """{(phase, role): frames} for the base's parts SvR has; two-person phases in one frame, the victim at the origin.

    SvR keeps each part in its own frame (the actor facing -z); the two frames face each other with their origins
    PAIR_GAP apart. WWE '13 keeps both in one frame: the victim's from its start, the attacker in front of it (-z) facing
    it. Fitted on WWE '13's copies of SvR moves (Arm Wringer Flip 1 / 2, Double Underhook Lock, Suplex 5, Celtic Knot,
    Back Elbow, Side Effect 1): attacker = SvR attacker turned 180 degrees + (0, -150) cm, both less the victim's start;
    the rest within 2-3 cm on the clean ones."""
    snodes, wnodes = T.nodes_of(sbody), T.nodes_of(wbody)
    bind = wnodes[[n[0] for n in wnodes].index('Bip')][2]
    out = {}
    phases = sorted({(int(nm[:4]), int(nm[4:])) for nm, _ in base_parts})
    for ph in sorted({p for p, _ in phases}):
        roles = [r for p, r in phases if p == ph and (ph, r) in svr]
        if not roles:
            continue
        fr = {r: T.retarget(S.parse(svr[(ph, r)]), snodes, wnodes, quiet=True)[0] for r in roles}
        if 0 in fr and 1 in fr:
            fr[0] = turn180(fr[0], bind)
            v0 = fr[1][0][2]
            shift = {0: (-v0[0], 0.0, -PAIR_GAP - v0[2]), 1: (-v0[0], 0.0, -v0[2])}
            fr = {r: [(k, eu, [a + b for a, b in zip(p, shift[r])]) for k, eu, p in f] for r, f in fr.items()}
        for r in roles:
            out[(ph, r)] = fr[r]
    return out


MAX_VARIANTS = 6  # SvR moves with more variants are sets (contexts of one name), not one move
MAX_GAP_CHANGE = 60.0  # cm: SvR's attacker-victim distance at the start against the base's; more = another situation
# (Double Underhook Suplex 5692, an Irish whip rebound: the victim runs in from 2 m, on a front grapple froze apart)


def start_gaps(base_parts, conv):
    """(base's, new) horizontal attacker-victim distance at the start of the first phase both have, or None."""
    for ph in sorted({p for p, _ in conv}):
        if (ph, 0) in conv and (ph, 1) in conv:
            b = {int(nm[4:]): bip_start(part_chunks(p)[0][1]) for nm, p in base_parts if int(nm[:4]) == ph}
            if b.get(0) and b.get(1):
                n0, n1 = conv[(ph, 0)][0][2], conv[(ph, 1)][0][2]
                return (math.hypot(b[0][0] - b[1][0], b[0][2] - b[1][2]), math.hypot(n0[0] - n1[0], n0[2] - n1[2]))
    return None


def yat2_rescale(c, n0, n1):
    """A YAT2 chunk (incl. head) with its event frames moved from an n0- to an n1-frame motion. YAT2: u16 1, u16 count,
    u32 table offset (0x0c), u32 data offset; table entries (u16 frame, u16 data offset, u16 event count, u16 0); the
    last group, at the motion's length - 2, holds the end event (type 0xfe): left where it was, a longer motion stops
    (freezes) there."""
    c = bytearray(c)
    b = 8
    _, n, tbl = struct.unpack_from('>HHI', c, b)
    last = 0
    for k in range(n):
        q = b + tbl + 8 * k
        f = struct.unpack_from('>H', c, q)[0]
        f2 = int(round(f * (n1 - 2) / float(max(1, n0 - 2))))
        f2 = max(last, min(f2, n1 - 2))
        struct.pack_into('>H', c, q, f2)
        last = f2
    return bytes(c)


def build_parts(base_parts, conv, tol=0.004):
    """The base record's parts with SvR's motions in: [(name, bytes)], {name: (base frames, new frames)}."""
    out, lens = [], {}
    for nm, p in base_parts:
        key = (int(nm[:4]), int(nm[4:]))
        ch = part_chunks(p)
        if key not in conv:
            out.append((nm, p))
            continue
        assert [t for t, _ in ch][:2] == [b'YANM', b'POF0'], [t for t, _ in ch]
        frames = conv[key]
        n0, n1 = yanm_len(ch[0][1]), frames[-1][0] + 1
        lens[nm] = (n0, n1)
        rest = b''.join(yat2_rescale(c, n0, n1) if t == b'YAT2' else c for t, c in ch[2:])
        out.append((nm, T.build_yanm(frames, T.BONES, T.thin(frames, T.BONES, tol, tol * 125), key[1]) + rest))
    return out, lens


def find_base(N, pacs, base):
    """[(file, group, bank, x)] where the base id's motion record is, and its odd-slot (direct) record."""
    sys_ = N
    locs, rec = [], None
    for f, d in pacs.items():
        for g, e in motion_index(N, d).items():
            for bank, bb in sys_.pach(d[e[2]:e[2] + e[3]]):
                for x, xb in sys_.pach(bb):
                    ents = dict(sys_.pach(xb))
                    if base in ents:
                        locs.append((f, g, bank, x))
                        if x % 2 and rec is None:
                            rec = ents[base]
    return locs, rec


def main(argv):
    ptools = None
    if '--ptools' in argv:
        i = argv.index('--ptools')
        ptools = argv[i + 1]
        del argv[i:i + 2]
    sys.path.insert(0, ptools or os.path.join(HERE, '..', 'pac'))
    import newmoves as N
    from menuicons import pach_build, unpack_any
    from pactool import load
    from bpec import bpe_wrap_c
    from bpe import bpe_wrap
    mpac, sbody, wbody, gdirs, out = argv[:5]
    specs = [a.split(':', 3) for a in argv[5:]]

    def gpath(rel):  # (several dirs: the first that has the file, e.g. the mod's taunt output, then the game's)
        return next((p for p in (os.path.join(g, rel) for g in gdirs.split(',')) if os.path.exists(p)), None)
    pacs = {f: load(gpath(f + '.pac')) for f in MOTS}
    m3 = load(gpath('m3.pac'))
    misc = load(gpath('misc.pac'))
    mvp = gpath('menu/mvMot.pac')
    mv = load(mvp) if mvp else None

    # ids in use anywhere (motions, database, records, preview scripts)
    used = set()
    for d in pacs.values():
        for g, e in motion_index(N, d).items():
            for bank, bb in N.pach(d[e[2]:e[2] + e[3]]):
                for x, xb in N.pach(bb):
                    used.update(m for m, _ in N.pach(xb))
    _, pe, ptop, A = N.prm_subs(m3)
    used.update(struct.unpack_from('>H', A[0], i)[0] for i in range(0, len(A[0]), 40))
    wu, we = N.entry(misc, 'MOVS', 'WAZE')
    recs = N.waze_records(wu)
    used.update(N.waze_id(r) for r in recs)
    if mv:
        mraw, me = N.entry(mv, 'MTDA', 'WAZA')
        mu = unpack_any(mraw) if mraw[:4] in (b'BPE ', b'ZLIB') else mraw
        scripts = dict(N.pach(mu))
        used.update(scripts)

    svr = svr_motions(mpac)
    items = []
    def attempt(sid, base, nid, name):
        """-> the new move (dict), or why the base does not fit (str)."""
        locs, rec = find_base(N, pacs, base)
        if not locs or rec is None:
            return 'WWE \'13 move %d has no motion' % base
        if nid == 'auto':
            # the base's hundred, else the nearest hundred its bank already has a slot pair for (slot = 2 * (id // 100 -
            # the bank's base) + role: the hundreds are nearly full, e.g. 503xx: none free, 506xx: 99)
            banks = {(f, g, b) for f, g, b, x in locs}
            have = collections.defaultdict(set)  # slot pair -> hundreds in it
            for f, d in pacs.items():
                for g, e in motion_index(N, d).items():
                    for b, bb in N.pach(d[e[2]:e[2] + e[3]]):
                        if (f, g, b) in banks:
                            for x, xb in N.pach(bb):
                                have[x // 2].update(m // 100 for m, _ in N.pach(xb))
            x0 = min(x for _, _, _, x in locs) // 2
            hs = sorted({h for v in have.values() for h in v if abs(h - base // 100) < 50},
                        key=lambda h: (h != base // 100, abs(h - base // 100)))
            nid = next((i for h in hs if h in have.get(h - base // 100 + x0, ())
                        for i in range(h * 100, h * 100 + 100) if i not in used), None)
            if nid is None:
                return 'no free id near %d' % base
        nid = int(nid)
        head, parts = split_record(unpack_any(rec))
        conv = {} if os.environ.get('MOVES09_COPY') else convert_move(svr[sid], sbody, wbody, parts)  # (test: base as is)
        if not conv and not os.environ.get('MOVES09_COPY'):
            return 'SvR\'s motion has none of the parts of %d (%s; SvR: %s)' % (
                base, ' '.join(nm for nm, _ in parts), ' '.join('%d/%d' % k for k in sorted(svr[sid])))
        gap = start_gaps(parts, conv)
        if gap and abs(gap[0] - gap[1]) > MAX_GAP_CHANGE:
            return 'the wrestlers start %d cm apart, on %d %d cm (another situation: a rebound, ...)' % (gap[1], base, gap[0])
        head = head.replace(b'%d\0' % base, b'%d\0' % nid, 1)
        for tol in (0.004, 0.008, 0.016, 0.03):  # (looser keys until the record is small enough to play)
            newparts, lens = build_parts(parts, conv, tol)
            raw = join_record(head, newparts)
            if len(raw) <= MAX_RECORD:
                break
        if len(raw) > MAX_RECORD:
            return 'record %d bytes on %d, over %d (the game drops bigger ones)' % (len(raw), base, MAX_RECORD)
        kept = [nm for nm, _ in parts if nm not in lens]
        return dict(sid=sid, base=base, nid=nid, name=name, raw=raw, locs=locs, lens=lens, gap=gap, kept=kept)

    for sid, bases, nid, name in specs:
        # several bases (best first, "a/b/c"): the first SvR's motion fits
        sid, it = int(sid), None
        nvar = len({v for v, _ in svr.get(sid, {})})
        if sid not in svr:
            why = ['SvR has no motion for it']
        elif nvar > MAX_VARIANTS:  # (e.g. Matt's Piledriver, 2803: 35 variants, the first a 42-frame piece)
            why = ['SvR\'s motion is a set of %d variants, not one move' % nvar]
        else:
            why = []
            for base in map(int, bases.split('/')):
                it = attempt(sid, base, nid, name)
                if isinstance(it, dict):
                    break
                why.append(it)
        if not isinstance(it, dict):
            print('skip %d: %s - %s' % (sid, name, '; '.join(why)))
            continue
        print('move %d %d %d' % (sid, it['nid'], it['base']))
        print('  %s <- SvR %d on %d: %s%s; start gap %s; %d KB%s' % (
            name, sid, it['base'], ', '.join('%s %d->%d frames' % (k, a, b) for k, (a, b) in sorted(it['lens'].items())),
            ('; kept the base\'s ' + ', '.join(it['kept'])) if it['kept'] else '',
            '%d / %d cm' % it['gap'][::-1] if it['gap'] else '-', len(it['raw']) // 1024,
            ('; not on ' + '; '.join(why)) if why else ''))
        used.add(it['nid'])
        items.append(it)

    os.makedirs(os.path.join(out, 'pac', 'menu'), exist_ok=True)
    done = []
    # ---- motions
    for f, d in pacs.items():
        mine = [(it, g, bank, x) for it in items for (ff, g, bank, x) in it['locs'] if ff == f]
        if not mine:
            continue
        for g, e in list(motion_index(N, d).items()):
            here = [(it, bank, x) for it, gg, bank, x in mine if gg == g]
            if not here:
                continue
            nb = []
            for bank, bb in N.pach(d[e[2]:e[2] + e[3]]):
                put = [(it, x) for it, b, x in here if b == bank]
                if put:
                    xs = dict(N.pach(bb))
                    for it, x in put:
                        old = dict(N.pach(xs[x]))[it['base']]
                        x = x + 2 * (it['nid'] // 100 - it['base'] // 100)  # the new id's slot (same role parity)
                        ents = dict(N.pach(xs[x])) if x in xs else {}
                        assert it['nid'] not in ents
                        # An even slot: the base's own record there, retitled. A move's slot pair holds two different
                        # records (Arm Drag / Gordbuster: 75 frames, flag 01 at x even; 234 frames, flag ff at x odd);
                        # the SvR motion is converted onto the odd ("direct") one. With it in both, the editor's preview
                        # played, but in a match the grapple stopped in its start (both still ~5 s, broke off) and a
                        # CPU's move left the match stuck (2026-12-01, Odin 2 Portal).
                        if x % 2 == 0 or os.environ.get('MOVES09_COPY') == '2':  # (test 2: in the odd slot too)
                            ou = unpack_any(old)
                            fst = struct.unpack_from('>I', ou, 12)[0]
                            ou = ou[:fst].replace(b'%d\0' % it['base'], b'%d\0' % it['nid'], 1) + ou[fst:]
                            ents[it['nid']] = bpe_wrap_c(ou) if old[:4] == b'BPE ' else T.zlib_part(ou, old)
                        else:
                            ents[it['nid']] = bpe_wrap_c(it['raw']) if old[:4] == b'BPE ' else T.zlib_part(it['raw'], old)
                        xs[x] = pach_build(sorted(ents.items()), align=4)
                    bb = pach_build(sorted(xs.items()), align=4)
                nb.append((bank, bb))
            d = N.replace_entry(d, e, pach_build(nb, align=4))
            e = motion_index(N, d)[g]
        open(os.path.join(out, 'pac', f + '.pac'), 'wb').write(N.compact(d))
        done.append('pac/%s.pac' % f)

    # ---- move database: the base's rows under the new id (sub 0: a reference to the base's own rows follows)
    A = {k: bytearray(v) for k, v in A.items()}
    lists = N.read_lists(A)
    for it in items:
        base, nid = it['base'], it['nid']
        for k, rs in N.RS.items():
            a, al = A[k], A[k + 10]
            R4 = [struct.unpack_from('>HHIHH', A[4], j) for j in range(0, len(A[4]), 12)]
            new = []
            for i in range(0, len(a), rs):
                if struct.unpack_from('>H', a, i)[0] != base:
                    continue
                rec, recl = bytearray(a[i:i + rs]), bytearray(al[i:i + rs])
                struct.pack_into('>H', rec, 0, nid)
                struct.pack_into('<H', recl, 0, nid)
                if k == 0 and struct.unpack_from('>H', rec, 20)[0] == base:
                    struct.pack_into('>H', rec, 20, nid)
                    struct.pack_into('<H', recl, 20, nid)
                ev = evl = None
                if k == 6:  # (start frames, lengths, button windows: sub 7)
                    def by(role):
                        b0, b1 = it['lens'].get('%04d%04d' % (rec[2], role), (1, 1))
                        return b1 / float(b0)
                    lists[bytes(rec[:4])] = N.scaled_lists(lists[bytes(a[i:i + 4])], by(rec[3]), by(0))
                if k == 4:
                    _, ph, st, n, _ = struct.unpack_from('>HHIHH', a, i)
                    seg = [j for j, r in enumerate(R4) if r[0] // 100 == base // 100]
                    at = (sum(r[3] for r in R4[:seg[0]]) + st) * 4
                    ev, evl = bytearray(A[5][at:at + n * 4]), bytearray(A[15][at:at + n * 4])
                    nm = '%04d%04d' % (ph >> 8, ph & 0xff)
                    if nm in it['lens']:
                        b0, b1 = it['lens'][nm]
                        for q in range(n):
                            c, fr = struct.unpack_from('>HH', ev, 4 * q)
                            f2 = min(int(round(fr * b1 / float(b0))), b1 - 1) if fr < 0xffff else fr
                            struct.pack_into('>HH', ev, 4 * q, c, f2)
                            struct.pack_into('<HH', evl, 4 * q, c, f2)
                new.append((rec, recl, ev, evl))
            for rec, recl, ev, evl in new:
                ks = [bytes(a[j:j + 4]) for j in range(0, len(a), rs)]
                assert bytes(rec[:4]) not in ks
                pos = bisect.bisect_left(ks, bytes(rec[:4]))
                if k == 4:
                    R = [struct.unpack_from('>HHIHH', a, j) for j in range(0, len(a), 12)]
                    blk = [j for j, r in enumerate(R) if r[0] // 100 == nid // 100]
                    if blk:
                        cum, seglen = sum(r[3] for r in R[:blk[0]]), sum(R[j][3] for j in blk)
                        assert blk[0] <= pos <= blk[-1] + 1
                    else:  # (a new segment)
                        cum, seglen = sum(r[3] for r in R[:pos]), 0
                    ins = (cum + seglen) * 4
                    A[5][ins:ins] = ev
                    A[15][ins:ins] = evl
                    n = len(ev) // 4
                    struct.pack_into('>IH', rec, 4, seglen, n)
                    struct.pack_into('<IH', recl, 4, seglen, n)
                a[pos * rs:pos * rs] = rec
                al[pos * rs:pos * rs] = recl
    N.write_lists(A, lists)
    N.lay_events(A)  # (the events above went in at the end of their hundred)
    p0 = pach_build([(p, bpe_wrap_c(bytes(A[p])) if len(A[p]) else bpe_wrap(b'')) for p in sorted(A)], align=16)
    parts = list(ptop)
    parts[0] = (0, p0)
    # PRM part 5 ("SMB", little-endian): u16 1 + u16 count after the tag, then 20-byte rows (u32 move id, u16 first
    # frame, u16 last frame, u16 15, u8 kind, u8 sub, u32 value (a reversal's move id, ...), u16 0, u16 row number).
    # Frame windows of a grapple (Arm Drag 1: 10-55 -> 36060); strikes have none. The base's rows, frames scaled, after
    # the base's own.
    k5 = [i for i, (p, _) in enumerate(parts) if p == 5]
    if k5 and parts[k5[0]][1][:4] == b'SMB\0':
        u5 = parts[k5[0]][1]
        rows = [bytearray(u5[8 + 20 * i:28 + 20 * i]) for i in range((len(u5) - 8) // 20)]
        for it in items:
            # key = variant << 16 | move id; the rows are in move id order (the game searches them: rows put after the
            # base's, out of order, left a copy of Arm Drag 1 standing still in the editor's preview, 2026-12-01)
            mine = [i for i, r in enumerate(rows) if i and struct.unpack_from('<I', r, 0)[0] & 0xffff == it['base']]
            if not mine:
                continue
            b0, b1 = it['lens'].get('00000000', (1, 1))
            new = []
            for i in mine:
                r = bytearray(rows[i])
                key = struct.unpack_from('<I', r, 0)[0]
                struct.pack_into('<I', r, 0, (key & 0xffff0000) | it['nid'])
                for o in (4, 6):
                    f = struct.unpack_from('<H', r, o)[0]
                    struct.pack_into('<H', r, o, min(int(round(f * b1 / float(b0))), b1 - 1))
                new.append(r)
            at = next((i for i in range(1, len(rows)) if struct.unpack_from('<I', rows[i], 0)[0] & 0xffff > it['nid']),
                      len(rows))
            rows[at:at] = new
            print('  %s: %d SMB rows' % (it['name'], len(new)))
        for i, r in enumerate(rows):
            struct.pack_into('<H', r, 18, i)
        u5 = bytearray(u5[:8]) + b''.join(rows) + u5[8 + 20 * ((len(u5) - 8) // 20):]
        struct.pack_into('<H', u5, 6, len(rows))
        parts[k5[0]] = (5, bytes(u5))
    m3 = N.replace_entry(m3, pe, pach_build(parts, align=4))
    open(os.path.join(out, 'pac', 'm3.pac'), 'wb').write(N.compact(m3))
    done.append('pac/m3.pac')

    # ---- move records
    for it in items:
        r = bytearray(next(r for r in recs if N.waze_id(r) == it['base']))
        r[24:88] = it['name'].encode('latin1')[:63].ljust(64, b'\0')
        struct.pack_into('<H', r, 152, it['nid'])
        recs.append(bytes(r))
    misc = N.replace_entry(misc, we, N.waze_build(wu, recs))
    open(os.path.join(out, 'pac', 'misc.pac'), 'wb').write(N.compact(misc))
    done.append('pac/misc.pac')

    # ---- preview scripts: the base's, with the motion id swapped and the end moved by the length change
    if mv:
        CR = bytes([13, 10])
        for it in items:
            if it['base'] not in scripts:
                print('  (no preview script for %d)' % it['base'])
                continue
            s = dict(N.pach(unpack_any(scripts[it['base']])))[0]
            s = unpack_any(s) if s[:4] in (b'BPE ', b'ZLIB') else s
            ls = s.split(CR)
            grow = max([0] + [b - a for a, b in it['lens'].values()])
            for i, ln in enumerate(ls):
                f = ln.split(b',')
                if len(f) > 3 and f[2] in (b'motn', b'motd') and f[3] == b'%d' % it['base']:
                    f[3] = b'%d' % (it['base'] if os.environ.get('MOVES09_SCRIPT_BASE') else it['nid'])  # (test: the base's motion)
                    ls[i] = b','.join(f)
                elif len(f) > 2 and f[2] == b'quit':
                    f[0] = b'%d' % (int(f[0]) + grow)
                    ls[i] = b','.join(f)
            scripts[it['nid']] = bpe_wrap_c(pach_build([(0, bpe_wrap_c(CR.join(ls)))], align=4))
        blob = pach_build(sorted(scripts.items()), align=4)
        mv = N.replace_entry(mv, me, bpe_wrap_c(blob) if mraw[:4] == b'BPE ' else blob)
        open(os.path.join(out, 'pac', 'menu', 'mvMot.pac'), 'wb').write(N.compact(mv))
        done.append('pac/menu/mvMot.pac')
    # moves.txt: the new ids, for the runtime (game/src/mod_moves.cpp): the game keeps only the motion records of ids
    # in its own lists (code), so a mod's new move ids must be added to them at load time
    with open(os.path.join(out, 'moves.txt'), 'w') as f:
        f.write('# <new move id> <base move id> (charport moves09.py): the runtime keeps the new motion where the base\'s is\n')
        for it in items:
            f.write('%d %d  # %s (SvR %d)\n' % (it['nid'], it['base'], it['name'], it['sid']))
    done.append('moves.txt')
    for f in done:
        print('wrote', os.path.join(out, f))


if __name__ == '__main__':
    main(sys.argv[1:])
