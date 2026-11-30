"""ssf09.py <DLC_HD.pac> <id> <outdir>: SvR 2009's select pictures of one superstar (SSFA / SSFB / SSFC) as DDS files."""
import sys, os, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s09 import epac, pach, unbpe
d = open(sys.argv[1], 'rb').read(); want = int(sys.argv[2]); os.makedirs(sys.argv[3], exist_ok=True)
for g, n, off, size in epac(d):
    if not n.startswith('SSF'): continue
    outer = pach(d[off:off+size]); inner = pach(unbpe(outer[0][1]))
    ids = [i for i, _ in inner]
    print(n, len(inner), 'ids', ids[:6], '...', ids[-4:], 'has', want, want in ids)
    for i, b in inner:
        if i == want:
            x = unbpe(b)
            h, w = struct.unpack('<II', x[12:20])
            print('  ', n, len(x), x[:4], '%dx%d' % (w, h), x[84:88])
            open(os.path.join(sys.argv[3], '%s_%d.dds' % (n, want)), 'wb').write(x)
