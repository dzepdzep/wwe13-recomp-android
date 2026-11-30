"""moveset09.py <svr09 misc.pac> <svr09 chEtc.pac> <w13 WAZE (raw)> <w13 chEtc.pac> <ptools dir> <svr id> [report]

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


def main(svr_misc, svr_etc, w13_waze, w13_etc, ptools, sid, report=None, overrides=None):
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
    # named overrides for the slots that define a superstar (WWE '13: 0x22 / 0x24 signatures, 0x26 / 0x28 finishers, 0x3a a
    # finisher variant; learned from CM Punk, Kofi, Cody, Sin Cara, Christian): "22=Whisper in the Wind,26=Twist of Fate"
    for spec in (overrides or '').split(','):
        if '=' not in spec:
            continue
        off, name = spec.split('=', 1)
        mid = w_by_name.get(name.strip().lower()) or w_by_name.get(base_name(name))
        if not mid:
            lines.append('override %s: "%s" NOT IN WWE 13' % (off, name))
            continue
        patches = [p for p in patches if p.split(':')[0] != off.lower()] + ['%s:%x' % (off.lower(), mid)]
        lines.append('override %s = %d %s' % (off, mid, w_name[mid]))
    if report:
        open(report, 'w').write('rosters: WWE 13 %d, SvR 2009 %d superstars; fields used in WWE 13: %d of 288, mapped: %d; moves: %s\n' % (
            len(real_w), len(real_s), sum(1 for p in wpool if p), len(fmap), dict(stats)) + '\n'.join(lines) + '\n')
    print('fields mapped', len(fmap), 'moves', dict(stats), 'patches', len(patches))
    return ','.join(patches)


if __name__ == '__main__':
    ov = next((a[len('--set='):] for a in sys.argv if a.startswith('--set=')), None)
    print(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7] if len(sys.argv) > 7 else None, ov))
