#!/usr/bin/env python3
# addr_map_v4.tsv: functions chosen by opcode similarity (best >= 0.6, not claimed by a better 2K14 match), mid sites
# re-found inside the chosen function by an opcode window, data rows carried over. Columns: k14 kind w13 conf note
import sys, bisect
sys.argv = ['x']
exec(open("/home/claude/wwe13/tools13/k14port/simcheck.py").read().split("\nrows = ")[0])
rows = [l.rstrip('\n').split('\t') for l in open(T + 'k14port/addr_map_final.tsv')][1:]
used = [r for r in rows if r[4] == '1']
def cands(kf, guess):
    c = [] if guess == '-' else [int(guess, 16)]
    ss, v = anchors(kf)
    for a, n in v.most_common(4):
        if a not in c: c.append(a)
    return c
# every 2K14 function that used rows live in
kfuns = sorted({int(r[0], 16) if r[1] == 'func' else kfs[bisect.bisect_right(kfs, int(r[0], 16)) - 1] for r in used if r[1] != 'data'})
fmap = {r[0]: r[2] for r in rows if r[1] == 'func'}
best = {}
for kf in kfuns:
    g = fmap.get('%08X' % kf, '-')
    if g == '-':  # mid in a function with no func row: take the function holding the old mid guess
        m = [r[2] for r in used if r[1] == 'mid' and r[2] != '-' and kfs[bisect.bisect_right(kfs, int(r[0], 16)) - 1] == kf]
        if m: g = '%08X' % wfs[bisect.bisect_right(wfs, int(m[0], 16)) - 1]
    sc = sorted(((sim(kf, c), c) for c in cands(kf, g)), reverse=True)
    best[kf] = sc
# a WWE '13 function claimed by several 2K14 functions goes to the highest similarity
claim = {}
for kf, sc in best.items():
    if sc and sc[0][0] >= 0.6:
        c = sc[0][1]
        if c not in claim or claim[c][0] < sc[0][0]: claim[c] = (sc[0][0], kf)
choice = {}
for kf, sc in best.items():
    if sc and sc[0][0] >= 0.6 and claim[sc[0][1]][1] == kf:
        s = sc[0][0]; choice[kf] = (sc[0][1], 'sure' if s >= 0.8 else 'likely', 'sim %.2f' % s)
    elif sc and sc[0][0] >= 0.7:
        choice[kf] = (sc[0][1], 'shared', 'sim %.2f; WWE13 function also matches 2K14 %08X' % (sc[0][0], claim[sc[0][1]][1]))
    else:
        choice[kf] = (None, 'absent', 'best ' + ('%08X:%.2f' % (sc[0][1], sc[0][0]) if sc else 'none'))
kf_set = set(kfs)
def func_choice(kf):
    g = fmap.get('%08X' % kf, '-')
    sc = sorted(((sim(kf, c), c) for c in cands(kf, g)), reverse=True)
    if sc and sc[0][0] >= 0.8: return (sc[0][1], 'sure')
    return (None, 'absent')
out = ['k14\tkind\tw13\tconf\tnote']
for r in rows:
    if r[4] != '1': continue
    ka = int(r[0], 16)
    if r[1] == 'data':
        if (ka + 4) in kf_set:  # a function's last instruction (range end): follow the function choice
            kf = kfs[bisect.bisect_right(kfs, ka) - 1]
            c = choice.get(kf) or func_choice(kf)
            if c[0] is None: out.append('\t'.join([r[0], 'data', '-', 'absent', 'end of %08X (no WWE13 match)' % kf]))
            else: out.append('\t'.join([r[0], 'data', '%08X' % (fend(wfs, c[0]) - 4), c[1], 'end of %08X -> %08X' % (kf, c[0])]))
        else:
            out.append('\t'.join([r[0], 'data', r[2], 'carried', r[3]]))
        continue
    kf = ka if r[1] == 'func' else kfs[bisect.bisect_right(kfs, ka) - 1]
    wf_, conf, note = choice[kf]
    if wf_ is None: out.append('\t'.join([r[0], r[1], '-', conf, note])); continue
    if r[1] == 'func':
        out.append('\t'.join([r[0], 'func', '%08X' % wf_, conf, note])); continue
    s, wa = mid_search(ka, kf, wf_)
    n = sum(1 for d in range(-24, 28, 4) if kf <= ka + d < fend(kfs, kf))
    mc = conf if s >= 1.5 * n else 'check'
    if conf == 'shared' and mc != 'check': mc = 'shared'
    out.append('\t'.join([r[0], 'mid', '%08X' % wa, mc, 'fn %08X %s; opwin %d/%d; was %s' % (wf_, note, s, 2 * n, r[2])]))
# hand checks (2026-11-26): bl sites read side by side; vtables found by the functions they point at
OV = {'825192D0': ('8249EA64', 'shared', 'hand: 2nd crowd draw variant in 2K14, same bl in WWE13'),
      '825194B4': ('8249EB6C', 'shared', 'hand: 2nd crowd draw variant in 2K14, same bl in WWE13'),
      '82A0DA58': ('82927854', 'shared', 'hand: bl site (window was one off)'),
      '82A0E338': ('82927854', 'shared', 'hand: bl site'),
      '8279AB04': (None, 'sure', 'hand: bl site checked'), '828131E4': (None, 'sure', 'hand: bl site checked'),
      '82BC32B8': (None, 'sure', 'hand: bl site checked'), '82BC4404': (None, 'sure', 'hand: bl site checked'),
      '82BFBD58': (None, 'sure', 'hand: bl site checked (args reordered)'),
      '821C2668': ('82131088', 'sure', 'hand: cycle vtable +40 (fns 83160208/831602C0)'),
      '821C2670': ('82131090', 'sure', 'hand: cycle vtable +24 (fns 83160210/83160280)'),
      '821C2678': ('82131098', 'sure', 'hand: cycle vtable +0 (fn 83160218)'),
      '826FA7C8': ('8263F658', 'sure', 'brute force sim 0.89 (2K14 added 826FA0B8 before it)'),
      '826FA0B8': (None, 'absent', 'hand: 2K14-only cage category-26 node; WWE13 goes 8263F600 -> 8263F658 with nothing between'),
      '826F9F08': ('8263F4A8', 'likely', 'brute force fn 8263F1D8 sim 0.78; tail identical'),
      '82C1F48C': ('82B07F34', 'sure', 'brute force fn 82B07EC8 sim 1.00; bl targets agree'),
      '82C29648': ('82B12418', 'sure', 'brute force sim 1.00'),
      '8200A410': (None, 'sure', 'hand: story part vtable, 2 entries agree with the function map, none disagree'),
      '82029628': (None, 'sure', 'hand: CWeapon vtable; ctor/dtor 8268B260/8268CBB0 (sim 0.89/0.92) load 8202A000'),
      '8206AF90': (None, 'sure', 'hand: skinned model vtable, 3 entries agree, none disagree'),
      '82082448': (None, 'sure', 'hand: scissor table, same bytes')}
for i, l in enumerate(out):
    q = l.split('\t')
    if q[0] in OV:
        a, c, n = OV[q[0]]
        out[i] = '\t'.join([q[0], q[1], a or q[2], c, n + '; ' + q[4]])
open(T + 'k14port/addr_map_v4.tsv', 'w').write('\n'.join(out) + '\n')
import collections
print(collections.Counter((l.split('\t')[1], l.split('\t')[3]) for l in out[1:]))
