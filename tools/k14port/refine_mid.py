#!/usr/bin/env python3
# Second look at mid rows marked check in rest_map_v2.tsv / addr maps: candidates in the chosen WWE13 function with the
# same instruction kind as the 2K14 site; wider window (+-64 bytes); for `bl X` sites the mapped target must agree.
import sys, re, bisect
FN = sys.argv[1]
exec(open("/home/claude/wwe13/tools13/k14port/simcheck.py").read().split("\nrows = ")[0])
fm = {}
for fn in ('addr_map_v4.tsv', 'rest_map_v2.tsv'):
    for l in open(T + 'k14port/' + fn).read().splitlines()[1:]:
        q = l.split('\t')
        if q[1] == 'func' and q[2] != '-' and q[3] in ('sure', 'shared', 'likely'): fm[int(q[0], 16)] = int(q[2], 16)
blre = re.compile(r'^bl 0x([0-9a-f]+)$')
def score(ka, kf, wa, wf_, R=64):
    ke, we = fend(kfs, kf), fend(wfs, wf_); sc = n = 0
    for d in range(-R, R + 4, 4):
        a, b = ka + d, wa + d
        if not (kf <= a < ke and wf_ <= b < we): continue
        n += 1; kx, wx = word(KI, a), word(WI, b)
        sc += 2 if kx == wx else (1 if opsig(kx) == opsig(wx) else 0)
    return sc, n
fn = FN
lines = open(T + 'k14port/' + fn).read().splitlines()
fixed = 0
for i, l in enumerate(lines[1:], 1):
    q = l.split('\t')
    if q[1] != 'mid' or q[3] != 'check' or q[2] == '-': continue
    ka = int(q[0], 16); kf = kfs[bisect.bisect_right(kfs, ka) - 1]
    m = re.search(r'fn ([0-9A-F]{8})', q[4]); wf_ = int(m.group(1), 16) if m else wfs[bisect.bisect_right(wfs, int(q[2], 16)) - 1]
    ksig = opsig(word(KI, ka)); kb = blre.match(k.get(ka, ''))
    cands = []
    for wa in range(wf_, fend(wfs, wf_), 4):
        if opsig(word(WI, wa)) != ksig: continue
        if kb:
            wb = blre.match(w.get(wa, '')); tk = int(kb.group(1), 16)
            if tk in fm and (not wb or int(wb.group(1), 16) != fm[tk]): continue
        s, n = score(ka, kf, wa, wf_); cands.append((s / max(n, 1), s, n, wa))
    cands.sort(reverse=True)
    if not cands: continue
    best = cands[0]; second = cands[1][0] if len(cands) > 1 else 0
    ok = best[0] >= 1.2 and best[0] - second >= 0.15 or (kb and int(kb.group(1), 16) in fm and len(cands) == 1)
    if ok:
        q[2] = '%08X' % best[3]; q[3] = 'sure'; q[4] += '; refined %.2f vs %.2f (%d cands)' % (best[0], second, len(cands)); fixed += 1
    else:
        q[4] += '; refine best %08X %.2f vs %.2f' % (best[3], best[0], second)
    lines[i] = '\t'.join(q)
open(T + 'k14port/' + fn, 'w').write('\n'.join(lines) + '\n')
print('fixed', fixed)
