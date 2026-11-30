import sys, os, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s09 import epac, pach, unbpe
d = open(sys.argv[1], 'rb').read()
for g, n, off, size in epac(d):
    print(g, n, hex(off), size, d[off:off+4])
    if n.strip() == 'DAT':
        sub = pach(d[off:off+size])
        print(' entries', len(sub))
        for eid, b in sub:
            r = unbpe(b)
            names = [x.decode('latin1') for x in r[:0x140].split(b'\x00') if len(x) >= 4 and all(32 <= c < 127 for c in x)]
            print('  id', eid, len(r), names[:3])
