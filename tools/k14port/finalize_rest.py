#!/usr/bin/env python3
# rest_map.tsv (first pass for 2K14 addresses outside src/renderer_*) -> rest_map_v2.tsv: functions by opcode similarity
# (guess + string votes; brute force when < 0.8), mid sites by opcode window in the chosen function, data range-ends by the
# function choice, other data carried with its first-pass label. Columns: k14 kind w13 conf note
import sys, bisect, collections, difflib
exec(open("/home/claude/wwe13/tools13/k14port/simcheck.py").read().split("\nrows = ")[0])
rows = [l.rstrip('\n').split('\t') for l in open(T + 'k14port/rest_map.tsv')][1:]
fmap = {r[0]: r[2] for r in rows if r[1] == 'func'}
for l in open(T + 'k14port/addr_map_v4.tsv').read().splitlines()[1:]:
    q = l.split('\t')
    if q[1] == 'func' and q[2] != '-': fmap.setdefault(q[0], q[2])
wseq = {}
def brute(kf):
    ks = seq(KI, kfs, kf); n = len(ks); kh = collections.Counter(ks); res = []
    for f in wfs:
        m = (fend(wfs, f) - f) // 4
        if not (0.7 * n <= m <= 1.3 * n + 2): continue
        if f not in wseq: wseq[f] = seq(WI, wfs, f)
        if sum((kh & collections.Counter(wseq[f])).values()) < 0.6 * n: continue
        res.append((difflib.SequenceMatcher(None, ks, wseq[f], autojunk=False).ratio(), f))
    res.sort(reverse=True); return res[:2]
memo = {}
def choose(kf):
    if kf in memo: return memo[kf]
    g = fmap.get('%08X' % kf, '-')
    c = [] if g == '-' else [int(g, 16)]
    ss, v = anchors(kf)
    for a, n in v.most_common(3):
        if a not in c: c.append(a)
    sc = sorted(((sim(kf, x), x) for x in c), reverse=True)
    how = 'sim'
    if not sc or sc[0][0] < 0.8:
        b = brute(kf)
        if b and (not sc or b[0][0] > sc[0][0]): sc = b; how = 'brute'
    size = (fend(kfs, kf) - kf) // 4
    if sc and sc[0][0] >= 0.8:
        amb = len(sc) > 1 and sc[1][0] >= sc[0][0] - 0.02 and sc[1][1] != sc[0][1]
        r = (sc[0][1], 'check' if amb and size < 24 else ('sure' if not amb else 'check'), '%s %.2f%s' % (how, sc[0][0], ' tie %08X' % sc[1][1] if amb else ''))
    elif sc and sc[0][0] >= 0.6:
        r = (sc[0][1], 'likely', '%s %.2f' % (how, sc[0][0]))
    else:
        r = (None, 'absent', 'best ' + ('%08X:%.2f' % (sc[0][1], sc[0][0]) if sc else 'none'))
    memo[kf] = r; return r
kf_set = set(kfs)
out = ['k14\tkind\tw13\tconf\tnote']
for i, r in enumerate(rows):
    ka = int(r[0], 16); kind = r[1]
    if kind == 'data':
        if (ka + 4) in kf_set and ka in k:
            kf = kfs[bisect.bisect_right(kfs, ka) - 1]; wf_, conf, note = choose(kf)
            out.append('\t'.join([r[0], 'data', '%08X' % (fend(wfs, wf_) - 4) if wf_ else '-', conf, 'end of %08X %s' % (kf, note)]))
        else:
            conf = 'sure' if r[3].startswith('data') and '/' in r[3] and r[3].split()[1].split('/')[0] == r[3].split()[1].split('/')[1] else ('absent' if r[2] == '-' else 'check')
            out.append('\t'.join([r[0], 'data', r[2], conf, r[3]]))
        continue
    kf = ka if kind == 'func' else kfs[bisect.bisect_right(kfs, ka) - 1]
    if kind == 'func' and ka not in kf_set: kf = kfs[bisect.bisect_right(kfs, ka) - 1]
    wf_, conf, note = choose(kf)
    if wf_ is None: out.append('\t'.join([r[0], kind, '-', conf, note]))
    elif kind == 'func' and ka == kf: out.append('\t'.join([r[0], kind, '%08X' % wf_, conf, note]))
    else:
        s, wa = mid_search(ka, kf, wf_)
        n = sum(1 for d in range(-24, 28, 4) if kf <= ka + d < fend(kfs, kf))
        out.append('\t'.join([r[0], kind, '%08X' % wa, conf if s >= 1.5 * n else 'check', 'fn %08X %s; opwin %d/%d' % (wf_, note, s, 2 * n)]))
    if i % 100 == 0: print(i, len(rows), flush=True)
open(T + 'k14port/rest_map_v2.tsv', 'w').write('\n'.join(out) + '\n')
print(collections.Counter((l.split('\t')[1], l.split('\t')[3]) for l in out[1:]))
