#!/usr/bin/env python3
# Third check of the 2K14 -> WWE '13 map (used_in_code rows): string anchors on the containing function, then for mid
# sites an opcode-window search inside the anchored WWE '13 function. Uses the TU image (xex/w13tu.bin), which matches
# the generated code. Writes addr_map_v3.tsv: k14 kind w13 status note.
import sys, bisect, struct
sys.argv = ['x']
exec(open('/home/claude/wwe13/tools13/k14port/strmatch.py').read().split("if __name__")[0])
def word(img, a): return struct.unpack_from('>I', img, a - BASE)[0]
def opsig(x):
    op = x >> 26
    if op in (19, 31, 59, 63): return (op, (x >> 1) & 0x3FF)
    if op in (16, 18): return (op, x & 3)
    return (op,)
def mid_search(ksite, kfun, wfun):
    ke, we = fend(kfs, kfun), fend(wfs, wfun)
    best = (-1, None)
    for wa in range(wfun, we, 4):
        sc = 0; n = 0
        for d in range(-24, 28, 4):
            ka, wb = ksite + d, wa + d
            if not (kfun <= ka < ke and wfun <= wb < we): continue
            n += 1
            kx, wx = word(KI, ka), word(WI, wb)
            sc += 2 if kx == wx else (1 if opsig(kx) == opsig(wx) else 0)
        if n and sc > best[0]: best = (sc, wa)
    return best
rows = [l.rstrip('\n').split('\t') for l in open(T + 'k14port/addr_map_final.tsv')][1:]
func_map = {int(r[0], 16): r[2] for r in rows if r[1] == 'func'}
out = ['k14\tkind\tw13\tstatus\tnote']
cache = {}
def anchor_fun(kfun):
    if kfun not in cache:
        ss, v = anchors(kfun)
        su = set(ss); present = [s for s in su if s in wstr]
        top = v.most_common(2)
        cache[kfun] = (su, present, top)
    return cache[kfun]
for r in rows:
    ka = int(r[0], 16); kind = r[1]; guess = r[2]; used = r[4]
    if used != '1':
        continue
    if kind == 'data':
        out.append('\t'.join([r[0], kind, guess, 'unchecked', r[3]])); continue
    kfun = ka if kind == 'func' else kfs[bisect.bisect_right(kfs, ka) - 1]
    su, present, top = anchor_fun(kfun)
    g = int(guess, 16) if guess != '-' else 0
    gfun = wfs[bisect.bisect_right(wfs, g) - 1] if g else 0
    if not su:
        status, wf_ = 'no-strings', gfun
    elif not present:
        status, wf_ = 'absent-in-w13', 0
    else:
        tf = top[0][0]
        tie = len(top) > 1 and top[1][1] == top[0][1]
        if tf == gfun and not tie: status, wf_ = 'str-ok', gfun
        elif tie and gfun in (top[0][0], top[1][0]): status, wf_ = 'str-tie-ok', gfun
        elif tie: status, wf_ = 'str-tie', 0
        else: status, wf_ = 'str-fixed', tf
        if len(present) < len(su) and status != 'str-tie': status += '+partial(%d/%d)' % (len(present), len(su))
    w13 = '-'
    note = r[3]
    if wf_:
        if kind == 'func': w13 = '%08X' % wf_
        else:
            sc, wa = mid_search(ka, kfun, wf_)
            w13 = '%08X' % wa if wa else '-'
            note = 'opwin %d; was %s' % (sc, guess)
    out.append('\t'.join([r[0], kind, w13, status, note]))
open(T + 'k14port/addr_map_v3.tsv', 'w').write('\n'.join(out) + '\n')
import collections
print(collections.Counter((l.split('\t')[1], l.split('\t')[3].split('+')[0]) for l in out[1:]))
