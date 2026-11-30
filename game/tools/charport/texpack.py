"""Texture packs (attire part 10 / 11 / 12 ...): the same container in SvR 2009 and WWE '13.
LE header: count, 0x100, 0, 0x10; per texture 32 bytes: name[16], "dds\\0", size, offset, 0; then the DDS files back to back.
  python3 texpack.py <pack> ...            lists each pack's textures
  python3 texpack.py --roundtrip <pack>     rebuilds it and compares
"""
import struct
import sys


def read(d):
    n = struct.unpack('<I', d[:4])[0]
    if not (0 < n < 64) or struct.unpack('<I', d[4:8])[0] != 0x100:
        return None
    out = []
    for i in range(n):
        e = d[16 + 32 * i:48 + 32 * i]
        name = e[:16].split(b'\0')[0].decode('latin1')
        size, off = struct.unpack('<II', e[20:28])
        out.append((name, d[off:off + size], e))
    return out


def build(textures, template_hdr=None):
    """textures: [(name, dds bytes)]; returns the pack."""
    hdr = bytearray(template_hdr[:16] if template_hdr else struct.pack('<IIII', 0, 0x100, 0, 0x10))
    struct.pack_into('<I', hdr, 0, len(textures))
    ents, data = bytearray(), bytearray()
    base = 16 + 32 * len(textures)
    for name, dds in textures:
        ents += name.encode('latin1').ljust(16, b'\0')[:16] + b'dds\0' + struct.pack('<III', len(dds), base + len(data), 0)
        data += dds
        data += bytes(-(base + len(data)) % 16)  # (each texture starts 16-aligned)
    return bytes(hdr + ents + data)


def describe(dds):
    h, w = struct.unpack('<II', dds[12:20])
    fourcc = dds[84:88].decode('latin1', 'replace').strip('\0') or 'raw'
    return '%dx%d %s' % (w, h, fourcc)


if __name__ == '__main__':
    if sys.argv[1] == '--roundtrip':
        d = open(sys.argv[2], 'rb').read()
        t = read(d)
        o = build([(n, b) for n, b, _ in t], d[:16])
        print('same' if o == d else 'DIFF (%d vs %d)' % (len(o), len(d)))
    else:
        for p in sys.argv[1:]:
            d = open(p, 'rb').read()
            t = read(d)
            print(p.split('/')[-1], len(d), '|', ', '.join('%s %s' % (n, describe(b)) for n, b, _ in t) if t else 'not a texture pack')
