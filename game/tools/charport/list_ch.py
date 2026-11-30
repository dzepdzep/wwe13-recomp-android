import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s09 import epac
for f in sorted(glob.glob(sys.argv[1] + '/*.pac')):
    d = open(f, 'rb').read(0x4000)
    import struct
    dlen = struct.unpack('<I', d[4:8])[0]
    names = []
    for p in range(0x800, 0x800 + dlen, 12):
        n = d[p:p+4].decode('latin1'); a, b = struct.unpack('<II', d[p+4:p+12])
        names.append(n if b else '[' + n + ']')
    print(os.path.basename(f), ' '.join(names))
