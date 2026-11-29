#!/usr/bin/env python3
# Struct offsets the 2K14 renderer code uses: every small integer constant (inline constexpr ... = N) in src/renderer_*
# and src/scene_live, with the guest addresses cited on its line / the comment lines above. For each cited code address
# in a mapped function, the aligned memory ops with displacement N vote for the WWE13 displacement.
# Out: offsets_map.tsv  file  name  k14  w13  status  evidence
import os, re, pickle, bisect, collections
exec(open("/home/claude/wwe13/tools13/k14port/simcheck.py").read().split("\nrows = ")[0])
DP = pickle.load(open(T + 'k14port/disp_pairs.pkl', 'rb'))
def lis_based(img, a, reg):
    for b in range(a - 4, a - 40, -4):
        x = word(img, b)
        if (x >> 26) == 15 and ((x >> 21) & 31) == reg: return True
        if ((x >> 21) & 31) == reg and (x >> 26) not in (36, 37, 38, 39, 44, 45, 52, 53, 54, 55, 62): return False
    return False
# per 2K14 function: disp -> Counter(w disp), excluding lis-based (global data) operands
FD = {}
for kf, (wf_, lst) in DP.items():
    c = collections.defaultdict(collections.Counter)
    for ka, wa, op, dk, dw in lst:
        if lis_based(KI, ka, (word(KI, ka) >> 16) & 31): continue
        c[dk][dw] += 1
    FD[kf] = c
SRC = '/home/claude/k14src/src/'
cre = re.compile(r'\b(k[A-Za-z0-9_]+)\s*=\s*(\d+|0x[0-9A-Fa-f]{1,4})u?\b')
are = re.compile(r'(?:sub_|0x)(8[2-3][0-9A-Fa-f]{6})\b')
rows = []
FILEADDR = {}
for d in ('renderer_scene', 'renderer_adapter', 'renderer_game', 'renderer_host', 'renderer', 'scene_live'):
    for root, _, fs in os.walk(SRC + d):
        for f in fs:
            if not f.endswith(('.h', '.cpp')): continue
            L = open(os.path.join(root, f), errors='ignore').read().split('\n')
            for i, line in enumerate(L):
                if 'constexpr' not in line: continue
                code = line.split('//')[0]
                cs = [(n, int(v, 0)) for n, v in cre.findall(code)]
                cs = [(n, v) for n, v in cs if 4 <= v < 0x8000 and not n.startswith(('kLr', 'kSub', 'kAddr'))]
                if not cs: continue
                ctx = line
                j = i - 1
                while j >= 0 and j >= i - 4 and L[j].lstrip().startswith('//'): ctx = L[j] + ctx; j -= 1
                addrs = [int(a, 16) for a in are.findall(ctx)]
                fa = FILEADDR.setdefault(os.path.join(root, f), [int(a, 16) for a in are.findall('\n'.join(L))])
                for n, v in cs: rows.append((os.path.relpath(os.path.join(root, f), SRC), n, v, addrs, fa))
out = ['file\tname\tk14\tw13\tstatus\tevidence']
st = collections.Counter()
def vote(addrs, v):
    votes = collections.Counter(); seen = []
    for a in addrs:
        if not (0x82000000 <= a < 0x84000000): continue
        kf = kfs[bisect.bisect_right(kfs, a) - 1] if a >= kfs[0] else None
        if kf in FD and v in FD[kf]:
            votes.update(FD[kf][v]); seen.append('%08X' % kf)
    return votes, seen
for f, n, v, addrs, fa in rows:
    votes, seen = vote(addrs, v); tag = ''
    if not votes:
        votes, seen = vote(sorted(set(fa)), v); tag = 'file:'
        if sum(votes.values()) < 2: votes = collections.Counter()
    if not addrs and not votes: s, w13, ev = 'no-cite', '', ''
    elif not votes: s, w13, ev = 'no-evidence', '', 'cites ' + ' '.join('%08X' % a for a in addrs[:4])
    else:
        (w13v, c), tot = votes.most_common(1)[0], sum(votes.values())
        s = tag + ('same' if w13v == v else 'changed') + ('' if c >= 0.8 * tot else '?')
        w13 = str(w13v); ev = '%d/%d in %s' % (c, tot, ' '.join(sorted(set(seen))[:4]))
    st[s] += 1
    out.append('\t'.join([f, n, str(v), w13, s, ev]))
open(T + 'k14port/offsets_map.tsv', 'w').write('\n'.join(out) + '\n')
print(len(rows), st)
