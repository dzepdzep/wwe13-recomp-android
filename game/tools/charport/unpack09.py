"""unpack09.py <chNNN.pac> <outdir>: every attire's PACH parts, BPE expanded, as <attire>/<part>.<kind>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s09 import epac, pach, unbpe, tag
d = open(sys.argv[1], 'rb').read()
for g, n, off, size in epac(d):
    sub = pach(d[off:off+size])
    od = os.path.join(sys.argv[2], n.strip()); os.makedirs(od, exist_ok=True)
    for eid, b in sub:
        r = unbpe(b)
        t = tag(r)
        inner = pach(r)
        print(n, '%x' % eid, len(b), '->', len(r), t, ('PACH[%d] ' % len(inner) + ' '.join('%x:%s:%d' % (i, tag(unbpe(x)), len(unbpe(x))) for i, x in inner)) if inner else '')
        open(os.path.join(od, '%x.%s' % (eid, t.strip().replace('/', '_'))), 'wb').write(r)
        if inner:
            for i, x in inner:
                open(os.path.join(od, '%x_%x.%s' % (eid, i, tag(unbpe(x)).strip())), 'wb').write(unbpe(x))
