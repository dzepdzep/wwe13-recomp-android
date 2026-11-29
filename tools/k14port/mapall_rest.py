#!/usr/bin/env python3
"""Maps every 2K14 guest address the 2K14 renderer uses to WWE '13.
Out: k14port/rest_map.tsv  (k14  kind  w13  confidence  note)"""
import pickle, re, bisect, difflib, collections, sys
T = '/home/claude/wwe13/tools13/'
k, kf = pickle.load(open(T + 'idx_k14.pkl', 'rb'))
w, wf = pickle.load(open(T + 'idx_w13.pkl', 'rb'))
kfs = sorted(kf); wfs = sorted(wf)
S = '/tmp/claude-0/-home-claude/335abd15-8fef-5a34-9cc3-cc111d9729a4/scratchpad/'

def n2(s):
    s = re.sub(r'0x8[0-9a-f]{7}', 'A', s)
    return re.sub(r'-?\d+', 'N', s)

def fend(fs, f):
    i = bisect.bisect_right(fs, f)
    return fs[i] if i < len(fs) else f + 4000

def body(idx, fs, f):
    return [n2(idx.get(a, '?')) for a in range(f, fend(fs, f), 4)]

def owner(fs, a):
    i = bisect.bisect_right(fs, a) - 1
    return fs[i] if i >= 0 else None

# exact window index
def window(idx, a, L=12):
    return tuple(n2(idx.get(a + 4 * i, '??')) for i in range(L))
wmap = collections.defaultdict(list)
for f in wfs:
    wmap[window(w, f)].append(f)

# calls graph for context: k14 function -> callees, w13 same
callre = re.compile(r'^bl 0x(8[0-9a-f]{7})')
def callees(idx, fs, f):
    out = []
    for a in range(f, fend(fs, f), 4):
        m = callre.match(idx.get(a, ''))
        if m: out.append(int(m.group(1), 16))
    return out

subs = set(int(l.strip()[4:], 16) for l in open(S + 'k14_rest_subs.txt'))
hexes = set(int(l.strip()[2:], 16) for l in open(S + 'k14_rest_hex.txt'))
funcs = sorted(subs | {h for h in hexes if h in kf})
mids = sorted(h for h in hexes if h not in kf and h in k)
datas = sorted(h for h in hexes if h not in kf and h not in k)

fmap = {}   # k14 func -> (w13, conf)
# pass 1: unique exact
for f in funcs:
    r = wmap.get(window(k, f), [])
    if len(r) == 1: fmap[f] = (r[0], 'exact')
# global anchors: also map callees of mapped functions transitively (by position of bl in aligned bodies)
def align(f, g):
    a = body(k, kfs, f); b = body(w, wfs, g)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    m = {}
    for blk in sm.get_matching_blocks():
        for i in range(blk.size): m[blk.a + i] = blk.b + i
    return m, sm.ratio()

def local_offset(f):
    # median offset of nearest exactly mapped funcs
    keys = sorted(x for x, (y, c) in fmap.items() if c == 'exact')
    if not keys: return None
    i = bisect.bisect_left(keys, f)
    near = keys[max(0, i - 3):i + 3]
    offs = sorted(fmap[x][0] - x for x in near)
    return offs[len(offs) // 2]

# pass 2: ambiguous / none -> candidates by fuzzy around expected address
def fuzzy(f, cands=None):
    kb = body(k, kfs, f)
    if cands is None:
        off = local_offset(f)
        if off is None: return None
        exp = f + off
        i = bisect.bisect_left(wfs, exp)
        cands = wfs[max(0, i - 40):i + 40]
    best = None
    for g in cands:
        wb = body(w, wfs, g)
        if abs(len(wb) - len(kb)) > len(kb) * 0.4 + 6: continue
        r = difflib.SequenceMatcher(None, kb, wb, autojunk=False).ratio()
        if best is None or r > best[1]: best = (g, r)
    return best

for f in funcs:
    if f in fmap: continue
    r = wmap.get(window(k, f), [])
    if len(r) > 1:
        off = local_offset(f)
        g = min(r, key=lambda x: abs(x - (f + (off or 0))))
        fmap[f] = (g, 'nearest-of-%d' % len(r))
    else:
        b = fuzzy(f)
        if b and b[1] >= 0.6: fmap[f] = (b[0], 'fuzzy%.2f' % b[1])
        else: fmap[f] = (None, 'none' if not b else 'weak%.2f' % b[1])

def map_code(a):
    f = owner(kfs, a)
    if f is None: return None, 'nofunc'
    if f not in fmap:
        r = wmap.get(window(k, f), [])
        if len(r) == 1: fmap[f] = (r[0], 'exact')
        else:
            b = fuzzy(f)
            fmap[f] = (b[0], 'fuzzy%.2f' % b[1]) if b and b[1] >= 0.6 else (None, 'none')
    g, c = fmap[f]
    if g is None: return None, 'func ' + c
    m, ratio = align(f, g)
    i = (a - f) // 4
    if i in m:
        ok = n2(k.get(a, '?')) == n2(w.get(g + 4 * m[i], '!'))
        return g + 4 * m[i], 'mid(%s,%.2f%s)' % (c, ratio, '' if ok else ',insn-differs')
    # nearest aligned before
    j = max([x for x in m if x < i], default=None)
    if j is None: return None, 'unaligned'
    return g + 4 * (m[j] + (i - j)), 'mid-approx(%s,%.2f)' % (c, ratio)

# data: find lis/lo pairs in k14 code that build the address
lisre = re.compile(r'^lis (r\d+),(-?\d+)$')
lore = re.compile(r'^(?:addi (r\d+),(r\d+),(-?\d+)|[a-z]+ [rf]\d+,(-?\d+)\((r\d+)\))$')
need = set(datas)
refs = collections.defaultdict(list)
for a, s in k.items():
    m = lisre.match(s)
    if not m: continue
    reg, hi = m.group(1), int(m.group(2))
    for j in range(1, 7):
        t = k.get(a + 4 * j, '')
        n = lore.match(t)
        if not n: continue
        if n.group(1):
            if n.group(2) != reg: continue
            lo = int(n.group(3))
        else:
            if n.group(5) != reg: continue
            lo = int(n.group(4))
        d = ((hi << 16) + lo) & 0xFFFFFFFF
        if d in need and len(refs[d]) < 6: refs[d].append((a, a + 4 * j))
        break

def w_pair_value(la, loa):
    m = lisre.match(w.get(la, '')); n = lore.match(w.get(loa, ''))
    if not m or not n: return None
    lo = int(n.group(3)) if n.group(1) else int(n.group(4))
    return ((int(m.group(2)) << 16) + lo) & 0xFFFFFFFF

dmap = {}
for d in list(datas):
    if (d - 4) in k and d not in k:
        g, c = map_code(d - 4)
        if g:
            dmap[d] = (g + 4, 'range-end ' + c)
for d in datas:
    if d in dmap: continue
    votes = collections.Counter()
    for la, loa in refs.get(d, []):
        wl, _ = map_code(la); wlo, _ = map_code(loa)
        if wl and wlo:
            v = w_pair_value(wl, wlo)
            if v: votes[v] += 1
    if votes:
        v, n = votes.most_common(1)[0]
        dmap[d] = (v, 'data %d/%d refs' % (n, sum(votes.values())))
    else:
        dmap[d] = (None, 'data no-refs(%d)' % len(refs.get(d, [])))

with open(T + 'k14port/rest_map.tsv', 'w') as o:
    o.write('k14\tkind\tw13\thow\n')
    for f in funcs:
        g, c = fmap[f]; o.write('%08X\tfunc\t%s\t%s\n' % (f, '%08X' % g if g else '-', c))
    for a in mids:
        g, c = map_code(a); o.write('%08X\tmid\t%s\t%s\n' % (a, '%08X' % g if g else '-', c))
    for d in datas:
        g, c = dmap[d]; o.write('%08X\tdata\t%s\t%s\n' % (d, '%08X' % g if g else '-', c))
cnt = collections.Counter()
for l in open(T + 'k14port/rest_map.tsv').read().splitlines()[1:]:
    kk, kind, g, c = l.split('\t')
    q = 'unmapped' if g == '-' else ('sure' if (c == 'exact' or (c.startswith('mid(exact') and 'differs' not in c) or (c.startswith('range-end mid(exact') and 'differs' not in c) or c.startswith('data') and '/' in c and c.split()[1].split('/')[0] == c.split()[1].split('/')[1]) else 'check')
    cnt[(kind, q)] += 1
for x in sorted(cnt): print(x, cnt[x])
