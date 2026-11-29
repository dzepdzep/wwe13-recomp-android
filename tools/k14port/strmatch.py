#!/usr/bin/env python3
# String/const anchors: for a 2K14 function, the C strings it references (lis/addi pairs) and the WWE '13 functions that
# reference the same strings. Usage: strmatch.py K14FUNC [...]
import sys, re, collections, pickle, bisect
T = '/home/claude/wwe13/tools13/'
k, kf = pickle.load(open(T + 'idx_k14.pkl', 'rb')); w, wf = pickle.load(open(T + 'idx_w13.pkl', 'rb'))
kfs = sorted(kf); wfs = sorted(wf)
KI = open(T + 'xex/k14.bin', 'rb').read(); WI = open(T + 'xex/w13tu.bin', 'rb').read()
BASE = 0x82000000
lisre = re.compile(r'^lis (r\d+),(-?\d+)$')
lore = re.compile(r'^(?:addi (r\d+),(r\d+),(-?\d+)|[a-z]+ [rf]\d+,(-?\d+)\((r\d+)\))$')
def fend(fs, f):
    i = bisect.bisect_right(fs, f); return fs[i] if i < len(fs) else f + 4000
def refs_in(idx, a0, a1):
    out = []; regs = {}
    wr = re.compile(r'^[a-z.]+ (r\d+),')
    for a in range(a0, a1, 4):
        s = idx.get(a, '')
        m = lisre.match(s)
        if m:
            regs[m.group(1)] = int(m.group(2)); continue
        n = lore.match(s)
        if n:
            if n.group(1) and n.group(2) in regs:
                out.append(((regs[n.group(2)] << 16) + int(n.group(3))) & 0xFFFFFFFF)
            elif n.group(5) and n.group(5) in regs:
                out.append(((regs[n.group(5)] << 16) + int(n.group(4))) & 0xFFFFFFFF)
        d = wr.match(s)
        if d and not (n and n.group(1) is None) and d.group(1) in regs and not s.startswith(('st', 'cmp')):
            regs.pop(d.group(1), None)
        if s.startswith('bl '):
            for r in ('r3','r4','r5','r6','r7','r8','r9','r10','r11','r12'): regs.pop(r, None)
    return out
def cstr(img, a):
    o = a - BASE
    if o < 0 or o >= len(img): return None
    e = img.find(b'\0', o, o + 128)
    s = img[o:e] if e > o else b''
    return s if len(s) >= 4 and all(32 <= c < 127 for c in s) else None
# index of all w13 string refs: string -> set(funcs)
wstr = collections.defaultdict(set)
def build():
    for f in wfs:
        for d in refs_in(w, f, fend(wfs, f)):
            s = cstr(WI, d)
            if s: wstr[s].add(f)
    pickle.dump(dict(wstr), open(T + 'k14port/wstr.pkl', 'wb'))
try:
    wstr.update(pickle.load(open(T + 'k14port/wstr.pkl', 'rb')))
except Exception:
    build()
def anchors(f):
    ss = [cstr(KI, d) for d in refs_in(k, f, fend(kfs, f))]
    ss = [s for s in ss if s]
    votes = collections.Counter()
    for s in set(ss):
        for g in wstr.get(s, ()): votes[g] += 1
    return ss, votes
if __name__ == '__main__':
    for a in sys.argv[1:]:
        f = int(a, 16); ss, v = anchors(f)
        print('%08X strings %s' % (f, [s.decode() for s in ss][:6]))
        print('   w13 candidates', ['%08X:%d' % x for x in v.most_common(5)])
