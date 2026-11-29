#!/usr/bin/env python3
# Opcode-sequence similarity of each used 2K14 function vs its mapped WWE '13 function (and string-vote candidates).
import sys, difflib
sys.argv = ['x']
exec(open('/home/claude/wwe13/tools13/k14port/verify3.py').read().split("rows = [")[0])
def seq(img, fs, f): return [opsig(word(img, a)) for a in range(f, fend(fs, f), 4)]
def sim(kf, wf_):
    a, b = seq(KI, kfs, kf), seq(WI, wfs, wf_)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
rows = [l.rstrip('\n').split('\t') for l in open(T + 'k14port/addr_map_v3.tsv')][1:]
for r in rows:
    if r[1] != 'func': continue
    kf = int(r[0], 16)
    cands = []
    if r[2] != '-': cands.append(int(r[2], 16))
    ss, v = anchors(kf)
    for a, n in v.most_common(4):
        if a not in cands: cands.append(a)
    old = [x for x in open(T + 'k14port/addr_map_final.tsv') if x.startswith(r[0])][0].split('\t')[2]
    if old != '-' and int(old, 16) not in cands: cands.append(int(old, 16))
    sc = sorted(((sim(kf, c), c) for c in cands), reverse=True)
    print(r[0], r[3][:14].ljust(14), 'size', fend(kfs, kf) - kf, ' '.join('%08X:%.2f/%d' % (c, s, fend(wfs, c) - c) for s, c in sc[:3]))
