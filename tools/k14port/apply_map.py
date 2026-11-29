#!/usr/bin/env python3
# Rewrites 2K14 guest addresses in CODE (never comments or string literals) of the copied 2K14 sources to WWE '13 ones.
#   apply_map.py ROOT [FILES...] [--dry]   ROOT = wwe13j/k14rdr/src; FILES limits the run (never run twice over a file: a WWE13
#   address can equal another 2K14 key). Maps: rest_map_v2 + addr_map_v4 (sure/shared/likely) + extra.tsv.
# A changed line gets the old addresses in a comment: " /* k14:... */" before a trailing backslash, else "  // k14:...".
# Report: apply_map_report.tsv (file, line, text, mapped / UNMAPPED).
import re, os, sys
T = os.environ.get('K14PORT_T', os.path.dirname(os.path.abspath(__file__))) + '/'  # the maps' folder (and where the report goes)
M = {}
for fn, ok in (('rest_map_v2.tsv', ('sure', 'shared', 'likely')), ('addr_map_v4.tsv', ('sure', 'shared', 'likely')), ('extra.tsv', None)):
    if not os.path.exists(T + fn): continue
    for l in open(T + fn).read().splitlines()[1:]:
        q = l.split('\t')
        if len(q) < 4 or q[2] in ('-', ''): continue
        if ok and q[3] not in ok: continue
        M[int(q[0], 16)] = int(q[2], 16)
root = sys.argv[1]; dry = '--dry' in sys.argv
only = [os.path.abspath(a) for a in sys.argv[2:] if not a.startswith('--')]
rx = re.compile(r'(sub_|0x)(8[2-3][0-9A-Fa-f]{6})\b')
tok = re.compile(r'//.*|/\*.*?(\*/|$)|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
rep = []; changed_files = 0
def segments(line, inblock):
    """yields (text, is_code) pieces of one line; returns the new inblock state"""
    out = []; i = 0
    if inblock:
        e = line.find('*/')
        if e < 0: return [(line, False)], True
        out.append((line[:e + 2], False)); i = e + 2
    while i < len(line):
        m = tok.search(line, i)
        if not m:
            out.append((line[i:], True)); break
        if m.start() > i: out.append((line[i:m.start()], True))
        t = m.group(0)
        out.append((t, False)); i = m.end()
        if t.startswith('/*') and not t.endswith('*/'): return out, True
    return out, False
for d, _, fs in os.walk(root):
    if 'spirv' in d or '/spv' in d: continue
    for f in fs:
        if not f.endswith(('.h', '.cpp', '.inc')): continue
        p = os.path.join(d, f)
        if os.path.islink(p): continue
        if only and os.path.abspath(p) not in only: continue
        L = open(p, errors='ignore').read().split('\n'); ch = False; inblock = False
        for i, line in enumerate(L):
            segs, inblock = segments(line, inblock)
            olds = []
            def sub(m):
                a = int(m.group(2), 16)
                if a in M:
                    olds.append(m.group(0)); return m.group(1) + ('%08X' % M[a] if (m.group(2).upper() == m.group(2) or m.group(1) == 'sub_') else '%08x' % M[a])
                rep.append((os.path.relpath(p, root), i + 1, m.group(0), 'UNMAPPED')); return m.group(0)
            new = ''.join(rx.sub(sub, t) if code else t for t, code in segs)
            if olds:
                note = 'k14:' + ','.join(olds)
                rep.append((os.path.relpath(p, root), i + 1, ','.join(olds), 'mapped'))
                s = new.rstrip()
                if s.endswith('\\'): new = s[:-1].rstrip() + ' /* ' + note + ' */ \\'
                elif inblock: new = new + ' [' + note + ']'
                else: new = new + '  // ' + note
                L[i] = new; ch = True
        if ch:
            changed_files += 1
            if not dry: open(p, 'w').write('\n'.join(L))
with open(T + 'apply_map_report.tsv', 'w') as o:
    for r in rep: o.write('%s\t%d\t%s\t%s\n' % r)
um = [r for r in rep if r[3] == 'UNMAPPED']
print('files changed', changed_files, 'mapped refs', sum(1 for r in rep if r[3] == 'mapped'), 'unmapped refs', len(um), 'distinct unmapped', len({r[2] for r in um}))
