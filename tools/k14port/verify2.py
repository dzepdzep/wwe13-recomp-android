#!/usr/bin/env python3
# Callee check for the remaining unverified functions in addr_map2.tsv: of f's callees that map exactly, how many does the
# chosen WWE '13 function call too. Also tries every exact-window candidate and the fuzzy neighbours, keeping the best.
import sys, collections
sys.argv = ['x']
exec(open('/home/claude/wwe13/tools13/k14port/mapall.py').read().split('fmap = {}')[0])
def exact(f):
    r = wmap.get(window(k, f), []); return r[0] if len(r) == 1 else None
def score(f, g):
    kc = [exact(c) for c in callees(k, kfs, f)]; kc = [c for c in kc if c]
    if not kc: return None
    gc = set(callees(w, wfs, g))
    return sum(1 for c in kc if c in gc) / len(kc), len(kc)
rows = [l.split('\t') for l in open(T + 'k14port/addr_map2.tsv').read().splitlines()[1:]]
out = open(T + 'k14port/addr_map3.tsv', 'w'); out.write('k14\tkind\tw13\thow\n')
st = collections.Counter()
for kk, kind, g, c in rows:
    if kind != 'func' or c == 'exact' or c.startswith('callers'):
        out.write('\t'.join([kk, kind, g, c]) + '\n'); continue
    f = int(kk, 16)
    cands = set(wmap.get(window(k, f), []))
    if g != '-': cands.add(int(g, 16))
    # neighbours around the expected place
    exp = (int(g, 16) if g != '-' else None)
    if exp:
        i = bisect.bisect_left(wfs, exp); cands |= set(wfs[max(0, i - 6):i + 6])
    best = None
    for cand in cands:
        s = score(f, cand)
        if s and (best is None or s[0] > best[1][0]): best = (cand, s)
    if best and best[1][0] >= 0.75 and best[1][1] >= 2:
        newg = '%08X' % best[0]
        out.write('\t'.join([kk, kind, newg, 'callees %.2f of %d%s' % (best[1][0], best[1][1], '' if newg == g else ' (was %s %s)' % (g, c))]) + '\n')
        st['callees-ok' + ('' if newg == g else '-changed')] += 1
    else:
        out.write('\t'.join([kk, kind, g, c + (' callees %.2f/%d' % best[1] if best else ' no-callee-info')]) + '\n')
        st['still-check'] += 1
print(dict(st))
