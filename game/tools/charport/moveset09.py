"""moveset09.py <svr09 misc.pac> <svr09 chEtc.pac> <w13 WAZE (raw)> <w13 chEtc.pac> <ptools dir> <svr id> [report]
               [--set=<field hex>=<WWE '13 move name>,...] [--bases=<SvR move name>=<WWE '13 move name>;...]

The superstar's SvR moves WWE '13 lacks: printed as "new <field> <SvR id> <base id> <name>" for charport / moves09.py
(--bases: the WWE '13 move a new one copies, where the automatic pick is wrong); MS_DEBUG=<regex>: the picks' scores.

A SvR 2009 superstar's moveset as WWE '13 profile patches (roster.txt field 9: "off:value,..." hex, read by
game/src/roster_mods.cpp). The two games number their moves differently, so moves are matched by the move table's internal
name, and profile slots are matched by learning from the superstars both games have (same name in both CHAR/DAT):
for each WWE '13 slot the SvR slot whose move has the same name for the most of them.

Move tables (MOVS/WAZE in misc.pac), little-endian:
  SvR 2009: u32 0xff, u32 count, records of 144 bytes from 160: name[96] at +0, move id u16 at +120.
  WWE '13:  u32 0xff, u32 count, records of 160 bytes from 200: name at +0, move id u16 at +128.
Profiles (CHAR/PRO): SvR 248 u16, WWE '13 590 u16 (moves in the first 0x120).
"""
import collections
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s09 import epac, pach, unbpe  # noqa: E402


def table(w, base, size, id_off):
    cnt = struct.unpack('<I', w[4:8])[0]
    out = {}
    for k in range(cnt):
        r = base + size * k
        if r + size > len(w):
            break
        name = w[r:r + 96].split(b'\0')[0].decode('latin1').strip()
        mid = struct.unpack('<H', w[r + id_off:r + id_off + 2])[0]
        if name and mid and mid not in out:
            out[mid] = name
    return out


def base_name(n):
    return re.sub(r'\s+\d+$', '', n).strip().lower()


def svr_chetc(path, group_entry):
    d = open(path, 'rb').read()
    for g, n, o, s in epac(d):
        if n.strip() == group_entry:
            return {i: unbpe(b) for i, b in pach(d[o:o + s])}


def main(svr_misc, svr_etc, w13_waze, w13_etc, ptools, sid, report=None, overrides=None, bases=None):
    sys.path.insert(0, ptools)
    import port_wrestler as P
    d = open(svr_misc, 'rb').read()
    sw = next(d[o:o + s] for g, n, o, s in epac(d) if n.strip() == 'WAZE')
    s_name = table(sw, 160, 144, 120)
    w_name = table(open(w13_waze, 'rb').read(), 200, 160, 128)
    w_by_name = {}
    for mid, n in sorted(w_name.items()):
        w_by_name.setdefault(n.lower(), mid)
        w_by_name.setdefault(base_name(n), mid)
    # profiles + names of both games
    S = {i: struct.unpack('<248H', b[:496]) for i, b in svr_chetc(svr_etc, 'PRO').items() if len(b) >= 496}
    sdat = {i: b[0x3a - 4 + 4:].split(b'\0')[0] for i, b in svr_chetc(svr_etc, 'DAT').items()}
    wd = P.load(w13_etc)
    def w13(entry):
        blob = next(dict(P.raw_pach(wd[o:o + s])) for g, n, o, s, _, _ in P.epk8_entries(wd) if g == 'CHAR' and n == entry)
        return {k: P.unpack_any(v) for k, v in blob.items()}
    W = {i: struct.unpack('<590H', b[:1180]) for i, b in w13('PRO').items() if len(b) >= 1180}
    wdat = w13('DAT')
    def dname(b):
        for x in b[:0x140].split(b'\0'):
            if len(x) >= 3 and all(32 <= c < 127 for c in x):
                return x.decode('latin1').lower()
        return ''
    snames = {i: dname(b) for i, b in svr_chetc(svr_etc, 'DAT').items()}
    wnames = {i: dname(b) for i, b in wdat.items()}
    def key(n):  # "The Undertaker" / "Undertaker", "Rey Mysterio" / "rey mysterio '09"...
        n = re.sub(r"^the |['\s.\-]|\d+$", '', n or '')
        return n
    both = [i for i in W if i in S and 100 <= i < 500 and key(snames.get(i)) and key(snames.get(i)) == key(wnames.get(i))]
    _unused = [i for i in W if i in S and 100 <= i < 500 and key(snames.get(i)) and
            (key(snames.get(i)) == key(wnames.get(i)) or key(snames.get(i)) in key(wnames.get(i)) or key(wnames.get(i)) in key(snames.get(i)))]
    if len(sys.argv) > 8 and sys.argv[8] == '--roster':
        print('\n'.join('%d %s' % (i, wnames[i]) for i in sorted(wnames) if 100 <= i < 500 and wnames[i]))
    # Slot map, WWE '13 field -> SvR field, from what kind of moves each field holds across both whole rosters (2026-11-30;
    # same-superstar name votes alone placed 66-134 of 288: the movesets changed a lot between the games). A field's "pool" =
    # the move names (number suffix dropped) every superstar of that game has there; fields match by the cosine of their pools.
    def sn(v):
        return base_name(s_name[v]) if v in s_name else None
    def wn(v):
        return base_name(w_name[v]) if v in w_name else None
    real_w = [i for i in W if i >= 100 and i < 500 and wnames.get(i) and not re.search(r'test|move-set|crew|referee', wnames[i])]
    real_s = [i for i in S if i >= 100 and i < 500 and sum(1 for v in S[i][:104] if v in s_name) > 40]
    wpool = [collections.Counter(wn(W[i][wi]) for i in real_w if wn(W[i][wi])) for wi in range(0x120)]
    wids = [collections.Counter(W[i][wi] for i in real_w if W[i][wi] in w_name) for wi in range(0x120)]  # moves the field takes
    # WWE '13's superstars of the ported superstar's gender (profile +4: 0x4eb9 a woman, 0x4eb6 a man; --female for a woman):
    # the women have moves of their own a man's signatures / finishers do not take (the named overrides below)
    female = '--female' in sys.argv
    same_w = [i for i in real_w if (W[i][2] == 0x4eb9) == female]
    spool = [collections.Counter(sn(S[i][si]) for i in real_s if sn(S[i][si])) for si in range(248)]
    def cos(a, b):
        num = sum(a[k] * b[k] for k in a if k in b)
        return num / ((sum(v * v for v in a.values()) * sum(v * v for v in b.values())) ** .5 or 1)
    fmap, fscore = {}, {}
    for wi in range(0x120):
        if not wpool[wi]:
            continue
        best = max(range(248), key=lambda si: cos(wpool[wi], spool[si]))
        c = cos(wpool[wi], spool[best])
        if c >= 0.15:
            fmap[wi], fscore[wi] = best, c
    def toks(n):
        return set(re.findall(r'[a-z]+', n.lower())) - {'the', 'to', 'of', 'and', 'from', 'on', 'a'}
    # the superstar's moves: the same move when WWE '13 has it and the field takes it, else the most similar move the field
    # takes (by name words), else the copied superstar's move stays (never a move the field has not been seen with)
    src = S[sid]
    patches, lines = [], []
    stats = collections.Counter()
    # Every field WWE '13 uses gets one of the superstar's own SvR moves that WWE '13's superstars have in that field (the same
    # move family, else a WWE '13 move named nearly the same: half the name words shared), so the game takes it there. The
    # slot map's choice first, then the least-used move (spread over the fields), then the earlier SvR field. A field none of
    # the superstar's moves fits keeps the copied superstar's move.
    # (not taunts: SvR's are the superstar's own animations, "Jeff Hardy" / "Taunt Diva 5"; WWE '13 has none of them and a
    # name-alike would be a diva's or another superstar's taunt: the copied superstar's stay)
    own = [(si, s_name[src[si]]) for si in range(104) if src[si] in s_name and not re.search(r'taunt|diva', s_name[src[si]], re.I)]
    def sim(n, wnm):
        if base_name(n) == base_name(wnm):
            return 1.0
        t, u = toks(n), toks(wnm)
        for a, b in (('in', 'out'), ('front', 'back'), ('left', 'right'), ('up', 'down')):  # opposite moves
            if (a in t and b in u) or (b in t and a in u):
                return 0.0
        if ('diva' in t) != ('diva' in u):  # a divas' taunt / move set
            return 0.0
        return len(t & u) / (len(t | u) or 1)
    used = collections.Counter()
    for wi in range(0x120):
        if not wids[wi]:
            continue
        cands = []
        for si, n in own:
            for m2 in wids[wi]:
                sc = sim(n, w_name[m2])
                if sc >= 0.5:
                    cands.append((fmap.get(wi) != si, used[base_name(n)], -sc, -wids[wi][m2], si, n, m2))
        if not cands:
            stats['kept'] += 1
            continue
        _, _, sc, _, si, n, m2 = min(cands)
        used[base_name(n)] += 1
        how = 'same' if sc == -1.0 else 'similar'
        stats[how] += 1
        lines.append('%03x <- svr %03d %-30s -> %d %s (%s)' % (wi * 2, si, n, m2, w_name[m2], how))
        patches.append('%x:%x' % (wi * 2, m2))
    # named overrides for the slots that define a superstar (WWE '13: 0x22 / 0x24 signatures, 0x26 / 0x28 finishers, 0x3a the
    # alternate finisher; learned from CM Punk, Kofi, Cody, Sin Cara, Christian): "22=Whisper in the Wind,26=Twist of Fate".
    # 0x2a is not a finisher copy: every WWE '13 superstar has a 60xxx move there (Rock: Samoan Drop, Christian: Atomic Drop).
    # A name can be several moves of different kinds: "Twist of Fate" is 15592 (a move WWE '13 only has in 0x4a / 0x4c), 50296
    # and 50336 (front grapples) and 56016. The first by id (15592) in a finisher slot was no finisher at all: the move-set
    # editor showed NONE (Flip 2, 2026-12-02). So the move must be of a kind the slot holds: its id thousand among the ones
    # WWE '13's superstars have in that slot (or its group: 0x26 / 0x28 finishers, 0x22 / 0x24 signatures), twice at
    # least. Of those: the one named exactly ("Twist of Fate 1"), then one the superstar's own moveset already uses, then one
    # WWE '13's superstars have in the slot group,
    # then the most common id thousand there, then the lowest id.
    # (0x3a is a group of its own: it takes grapples only, Jeff's Swanton Bomb showed NONE there but fine in 0x28)
    groups = ((0x26, 0x28), (0x22, 0x24))
    # (not a move only the other gender's superstars have anywhere in their move-sets: "Twist of Fate 2" is Lita's, a man's
    # finisher slots showed NONE with it on the Hardys; Twist of Fate 1 is the men's. Flip 2, 2026-12-02)
    other = collections.Counter(m for i in real_w if i not in same_w for m in W[i][:0x120])
    mine = collections.Counter(m for i in same_w for m in W[i][:0x120])
    other_only = {m for m in other if m not in mine}
    own_ids = {int(p.split(':')[1], 16) for p in patches}
    def slot_move(off, name):
        group = next((g for g in groups if off in g), (off,))
        seen = collections.Counter()
        for o in group:
            seen.update(W[i][o // 2] for i in same_w if W[i][o // 2] in w_name)
        kinds = collections.Counter()
        for m, c in seen.items():
            kinds[m // 1000] += c
        want = name.strip().lower()
        cands = [m for m, n in w_name.items() if n.lower() == want or base_name(n) == base_name(want)]
        ok = [m for m in cands if kinds[m // 1000] >= 2 and m not in other_only]
        if not ok:
            return None, cands
        return min(ok, key=lambda m: (w_name[m].lower() != want, m not in own_ids, -seen[m], -kinds[m // 1000], m)), cands
    for spec in (overrides or '').split(','):
        if '=' not in spec:
            continue
        off, name = spec.split('=', 1)
        mid, cands = slot_move(int(off, 16), name)
        if not mid:
            lines.append('override %s: "%s" %s' % (off, name, 'NOT A MOVE THIS SLOT TAKES (%s)' % ', '.join(
                '%d %s' % (m, w_name[m]) for m in sorted(cands)) if cands else 'NOT IN WWE 13'))
            continue
        patches = [p for p in patches if p.split(':')[0] != off.lower()] + ['%s:%x' % (off.lower(), mid)]
        lines.append('override %s = %d %s' % (off, mid, w_name[mid]))
    # New moves (charport -> moves09.py) for the superstar's own SvR moves that did not get into the moveset (not his taunts,
    # fields 5-8: taunt09.py's). WWE '13 has the move by name: it goes in as it is ("put"). Else a new move ("new"): a copy
    # of a WWE '13 move (the base: its kind, phases, timing) with SvR's motion; the base named in the spec ("bases"), else the
    # one picked here: in the fields of the move's situation (front grapple, running, diving, ...: a field's WWE '13 id
    # hundreds against the SvR field's, from the WWE '13 moves of the same name the SvR roster has there; within 60 % of
    # the best free field), the field's move most like it by name, then by situation, id kind. The field: a free one (not a
    # move by its own name, not a named override, not taken by another new move) that takes the move (WWE '13's superstars
    # have it there, or moves of its id hundred), best situation, the move's stand-in's field first.
    # Printed: "put <field hex> <move id> <name>" / "new <SvR id> <field hex>:<base id>,... <name>" (the candidates, best
    # first: moves09.py takes the first base SvR's motion fits; charport makes the move and puts its id in that field).
    final = {p.split(':')[0]: int(p.split(':')[1], 16) for p in patches}
    have = {base_name(w_name[v]) for v in final.values() if v in w_name}
    fixed = {o.split('=')[0].strip().lower() for o in (overrides or '').split(',') if '=' in o}
    how_f = {int(ln[:3], 16) // 2: (int(ln[11:14]), ln.endswith('(same)')) for ln in lines if ' <- svr ' in ln}
    by_name = collections.defaultdict(list)
    for m, wn_ in sorted(w_name.items()):
        by_name[wn_.lower()].append(m)
    kinds = collections.defaultdict(collections.Counter)  # SvR id hundred -> WWE '13 id hundreds of the same-named moves
    for sm, sn_ in s_name.items():
        for m in by_name.get(sn_.lower(), ()):
            kinds[sm // 100][m // 100] += 1

    def kind(sid, m):
        k = kinds.get(sid // 100)
        return k[m // 100] / float(max(k.values())) if k else 0.0
    sfk = [collections.Counter() for _ in range(248)]
    for i in real_s:
        for si_ in range(104):
            for m in by_name.get(s_name.get(S[i][si_], '').lower(), ()):
                sfk[si_][m // 100] += 1
    wfk = [collections.Counter(m // 100 for m in wids[wi]) for wi in range(0x120)]
    dbg = os.environ.get('MS_DEBUG')

    def lookup(name):
        ms = by_name.get(name.lower()) or [m for m, wn_ in sorted(w_name.items()) if base_name(wn_) == base_name(name)]
        return ms[0] if ms else None
    taken = set()
    for si, n in own:
        if si in (5, 6, 7, 8) or base_name(n) in have:
            continue
        free = [wi for wi in range(0x120) if wids[wi] and wi not in taken and '%x' % (wi * 2) not in fixed
                and not how_f.get(wi, (0, 0))[1]]
        pick, m, how = None, lookup(n), 'put'
        if (bases or {}).get(n):
            m, how = lookup(bases[n]), 'new'
            if m is None:
                lines.append('new: svr %03d %-30s - base "%s" NOT IN WWE 13' % (si, n, bases[n]))
                continue
        if m is not None:
            fs = [wi for wi in free if m in wids[wi] or m // 100 in wfk[wi]]
            pick = max(((cos(wfk[wi], sfk[si]) + (0.5 if m in wids[wi] else 0) + (0.3 if how_f.get(wi, (-1,))[0] == si else 0)
                         + (0.1 if wi not in how_f else 0), wi) for wi in fs), default=None)
            pick = pick and (pick[1], m)
        if pick is None and how == 'put' and m is not None:  # (no free field takes WWE '13's: a new move in a field of its situation)
            lines.append('put: svr %03d %-30s - no free field for WWE 13\'s %d %s' % (si, n, m, w_name[m]))
        cands = [pick] if pick else []
        if pick is None and not (bases or {}).get(n):
            how = 'new'
            top = max([cos(wfk[wi], sfk[si]) for wi in free] or [0])
            scored = []
            for wi in free:
                c = cos(wfk[wi], sfk[si])
                if top < 0.2 or c < 0.6 * top:
                    continue
                for m2 in wids[wi]:
                    if m2 not in w_name:
                        continue
                    sc = (sim(n, w_name[m2]) * 2 + c + 0.4 * kind(src[si], m2)
                          + (0.3 if how_f.get(wi, (-1,))[0] == si else 0) + (0.1 if wi not in how_f else 0))
                    if dbg and re.search(dbg, n):
                        sys.stderr.write('%5.2f %-22s %03x %d %-28s sim %.2f cos %.2f kind %.2f\n' % (
                            sc, n, wi * 2, m2, w_name[m2], sim(n, w_name[m2]), c, kind(src[si], m2)))
                    scored.append((-sc, wi, m2))
            for _, wi, m2 in sorted(scored):  # the best few bases (moves09 takes the first SvR's motion fits)
                if m2 not in [c2[1] for c2 in cands] and len(cands) < 6:
                    cands.append((wi, m2))
        if not cands:
            lines.append('%s: svr %03d %-30s - no free field for it' % (how, si, n))
            continue
        wi, m = cands[0]
        taken.add(wi)
        have.add(base_name(n))
        if how == 'put':
            lines.append('put: svr %03d %-30s -> field %03x: %d %s' % (si, n, wi * 2, m, w_name[m]))
            patches = [p for p in patches if p.split(':')[0] != '%x' % (wi * 2)] + ['%x:%x' % (wi * 2, m)]
            print('put %x %d %s' % (wi * 2, m, n))
        else:
            lines.append('new: svr %03d %-30s -> %s' % (si, n, ', '.join('field %03x a copy of %d %s' % (
                c2[0] * 2, c2[1], w_name[c2[1]]) for c2 in cands)))
            print('new %d %s %s' % (src[si], ','.join('%x:%d' % (c2[0] * 2, c2[1]) for c2 in cands), n))
    if report:
        open(report, 'w').write('rosters: WWE 13 %d, SvR 2009 %d superstars; fields used in WWE 13: %d of 288, mapped: %d; moves: %s\n' % (
            len(real_w), len(real_s), sum(1 for p in wpool if p), len(fmap), dict(stats)) + '\n'.join(lines) + '\n')
    print('fields mapped', len(fmap), 'moves', dict(stats), 'patches', len(patches))
    return ','.join(patches)


if __name__ == '__main__':
    ov = next((a[len('--set='):] for a in sys.argv if a.startswith('--set=')), None)
    bs = dict(b.split('=', 1) for a in sys.argv if a.startswith('--bases=') for b in a[len('--bases='):].split(';') if '=' in b)
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    print(main(args[0], args[1], args[2], args[3], args[4], int(args[5]), args[6] if len(args) > 6 else None, ov, bs))
