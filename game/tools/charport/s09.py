"""SvR 2009 (360) EPAC reader, exploration."""
import struct, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import bpe_expand

def epac(d):
    assert d[:4] == b'EPAC'
    dlen = struct.unpack('<I', d[4:8])[0]
    base = 0x4000  # (ch102.pac: its first PACH at 0x4000, entry offset 0)
    out, group = [], None
    for p in range(0x800, 0x800 + dlen, 12):
        name = d[p:p+4].decode('latin1'); a, b = struct.unpack('<II', d[p+4:p+12])
        if b == 0: group = name; continue
        out.append((group, name, base + a * 0x800, b * 0x100))
    return out

def unbpe(e):
    if e[:4] == b'BPE ':
        _, csz, usz = struct.unpack('<III', e[4:16])
        return bpe_expand(e[16:16+csz], usz, False)[0]
    return e

def pach(blob):
    if blob[:4] != b'PACH': return None
    cnt = struct.unpack('<I', blob[4:8])[0]
    ents = [struct.unpack('<III', blob[8+12*i:20+12*i]) for i in range(cnt)]
    base = 8 + 12 * cnt
    return [(eid, blob[base+off:base+off+size]) for eid, off, size in ents]

def tag(b):
    t = b[:4]
    return t.decode('latin1') if all(32 <= c < 127 for c in t) else t.hex()

if __name__ == '__main__':
    d = open(sys.argv[1], 'rb').read()
    for g, n, off, size in epac(d):
        blob = d[off:off+size]
        sub = pach(blob)
        extra = ''
        if sub is not None:
            extra = ' PACH[%d]: ' % len(sub) + ' '.join('%x:%s:%d' % (i, tag(unbpe(b)[:4]) if b[:4]==b'BPE ' else tag(b), len(b)) for i, b in sub[:8])
        print('%s/%s off=%x size=%d %s%s' % (g, n, off, size, tag(blob), extra))
