#!/usr/bin/env python3
# findfunc.py K14FUNC... : best WWE '13 functions by opcode similarity (size within 30%), brute force.
import sys, difflib, collections
args = sys.argv[1:]
exec(open("/home/claude/wwe13/tools13/k14port/simcheck.py").read().split("\nrows = ")[0])
wseq = {}
for a in args:
    kf = int(a, 16); ks = seq(KI, kfs, kf); n = len(ks); kh = collections.Counter(ks)
    res = []
    for f in wfs:
        m = (fend(wfs, f) - f) // 4
        if not (0.7 * n <= m <= 1.3 * n + 2): continue
        if f not in wseq: wseq[f] = seq(WI, wfs, f)
        ws = wseq[f]
        if sum((kh & collections.Counter(ws)).values()) < 0.6 * n: continue
        res.append((difflib.SequenceMatcher(None, ks, ws, autojunk=False).ratio(), f))
    res.sort(reverse=True)
    print(a, n, ['%08X:%.2f' % (f, s) for s, f in res[:4]])
