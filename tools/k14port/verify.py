#!/usr/bin/env python3
# Re-checks the "check"/unmapped functions of addr_map.tsv by their callers: a caller mapped exactly to WWE '13 calls the
# right function at the aligned bl. Writes addr_map2.tsv.
import sys, collections, re
sys.argv = ['x']
src = open('/home/claude/wwe13/tools13/k14port/mapall.py').read().split('fmap = {}')[0]
exec(src)
rows = [l.split('\t') for l in open(T + 'k14port/addr_map.tsv').read().splitlines()[1:]]
callers = collections.defaultdict(list)
for a, s in k.items():
    m = callre.match(s)
    if m: callers[int(m.group(1), 16)].append(a)
def exact(f):
    r = wmap.get(window(k, f), [])
    return r[0] if len(r) == 1 else None
cache = {}
def aligned_call(site):
    f = owner(kfs, site); g = exact(f) if f else None
    if not g: return None
    if f not in cache:
        a = body(k, kfs, f); b = body(w, wfs, g)
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False); m = {}
        for blk in sm.get_matching_blocks():
            for i in range(blk.size): m[blk.a + i] = blk.b + i
        cache[f] = (g, m)
    g, m = cache[f]; i = (site - f) // 4
    if i not in m: return None
    s = w.get(g + 4 * m[i], ''); mm = callre.match(s)
    return int(mm.group(1), 16) if mm else None
out = open(T + 'k14port/addr_map2.tsv', 'w'); out.write('k14\tkind\tw13\thow\n')
stats = collections.Counter()
for kk, kind, g, c in rows:
    if kind != 'func' or c == 'exact':
        out.write('\t'.join([kk, kind, g, c]) + '\n'); continue
    f = int(kk, 16); votes = collections.Counter()
    for site in callers.get(f, [])[:40]:
        t = aligned_call(site)
        if t: votes[t] += 1
    if votes:
        t, n = votes.most_common(1)[0]
        tot = sum(votes.values())
        newg = '%08X' % t
        tag = 'callers %d/%d' % (n, tot)
        if g != '-' and g != newg: tag += ' (was %s %s)' % (g, c)
        elif g == newg: tag += ' (agrees with %s)' % c
        out.write('\t'.join([kk, kind, newg, tag]) + '\n')
        stats['callers-' + ('agree' if g == newg else 'changed' if g != '-' else 'new')] += 1
    else:
        out.write('\t'.join([kk, kind, g, c + ' (no mapped callers)']) + '\n'); stats['no-callers'] += 1
print(dict(stats))
