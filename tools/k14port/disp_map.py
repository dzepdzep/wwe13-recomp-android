#!/usr/bin/env python3
# Per mapped function pair: aligned load/store displacement pairs (2K14 disp -> WWE13 disp). Out: disp_pairs.pkl
#   {k14func: (w13func, [(k_addr, w_addr, opcode, k_disp, w_disp)])}
import pickle, difflib, struct, sys
exec(open("/home/claude/wwe13/tools13/k14port/simcheck.py").read().split("\nrows = ")[0])
MEM = set(range(32, 56)) | {58, 62}  # lwz..stfdu, ld/std
def disp(x):
    op = x >> 26
    if op in (58, 62): return op, (x & 0xFFFC) - (0x10000 if x & 0x8000 else 0), (x >> 16) & 31
    return op, (x & 0xFFFF) - (0x10000 if x & 0x8000 else 0), (x >> 16) & 31
pairs = {}
for fn in ('addr_map_final.tsv', 'addr_map_v4.tsv', 'rest_map.tsv', 'rest_map_v2.tsv'):
    for l in open(T + 'k14port/' + fn).read().splitlines()[1:]:
        q = l.split('\t')
        if q[1] != 'func' or q[2] == '-': continue
        if fn.endswith(('v4.tsv', 'v2.tsv')) and q[3] not in ('sure', 'shared', 'likely'): continue
        if not fn.endswith(('v4.tsv', 'v2.tsv')) and q[3] != 'exact': continue
        pairs[int(q[0], 16)] = int(q[2], 16)   # later (checked) files override
out = {}
for kf, wf_ in pairs.items():
    ka = list(range(kf, fend(kfs, kf), 4)); wa = list(range(wf_, fend(wfs, wf_), 4))
    if len(ka) > 6000 or len(wa) > 6000: continue
    kw = [word(KI, a) for a in ka]; ww = [word(WI, a) for a in wa]
    sm = difflib.SequenceMatcher(None, [opsig(x) for x in kw], [opsig(x) for x in ww], autojunk=False)
    lst = []
    for b in sm.get_matching_blocks():
        for i in range(b.size):
            x, y = kw[b.a + i], ww[b.b + i]
            if (x >> 26) in MEM and (x >> 26) == (y >> 26):
                ox, dx, rx = disp(x); oy, dy, ry = disp(y)
                if rx != 1:  # skip stack (r1)
                    lst.append((ka[b.a + i], wa[b.b + i], ox, dx, dy))
    out[kf] = (wf_, lst)
pickle.dump(out, open(T + 'k14port/disp_pairs.pkl', 'wb'))
n = sum(len(v[1]) for v in out.values()); d = sum(1 for v in out.values() for e in v[1] if e[3] != e[4])
print('funcs', len(out), 'mem pairs', n, 'differ', d)
