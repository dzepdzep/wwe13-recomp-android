#!/usr/bin/env python3
"""movedump.py <mod folder> <out.zip>

Collects what is needed to find out why a mod's new moves (moves09.py, moves.txt) do not start in a match, out of the
mod's own pacs (hundreds of MB): for every "<new id> <base id>" of moves.txt both ids' motion records from every group they are
in, their preview scripts, the move database (m3 PRM), the move records (misc WAZE) and the file index. A few MB; only for the mod's
owner, never for the repo. Reads the folder, changes nothing. Needs only Python 3 and this file.
"""
import mmap
import os
import re
import struct
import sys
import zipfile
import zlib

MOTION = ('ZMVM', 'ZMOT', 'ZMBS', 'CAV')


def entries(d):
    """(group, name, offset, size) of an EPK8 file."""
    if d[:4] != b'EPK8':
        raise ValueError('not an unpacked EPK8 file')
    p = 0x800
    while p + 12 <= 0x4000 and d[p:p + 4].strip(b'\0'):
        group = d[p:p + 4].decode('latin1').strip()
        count, kind = struct.unpack('<HH', d[p + 4:p + 8])
        p += 12
        n = 8 if kind & 1 else 4
        for _ in range(count * 4 // (n + 8)):
            off, size = struct.unpack('<II', d[p + n:p + n + 8])
            yield group, d[p:p + n].decode('latin1').strip(), 0x4000 + off * 0x800, size * 0x100
            p += n + 8


def pach(d, at, size):
    """[(id, offset, size)] of a PACH at d[at:at + size]; []: it is none."""
    if d[at:at + 4] != b'PACH':
        return []
    n = struct.unpack('<I', d[at + 4:at + 8])[0]
    if 8 + 12 * n > size:
        return []
    t = d[at + 8:at + 8 + 12 * n]
    return [(i, at + 8 + 12 * n + o, s) for i, o, s in struct.iter_unpack('<III', t)]


def unbpe(src, size):
    out, p = bytearray(), 0
    while p < len(src) and len(out) < size:
        left, right, c = list(range(256)), [0] * 256, 0
        while c < 256:
            n = src[p]; p += 1
            if n > 127:
                c += n - 127; n = 0
            if c == 256:
                break
            for _ in range(n + 1):
                left[c] = src[p]; p += 1
                if left[c] != c:
                    right[c] = src[p]; p += 1
                c += 1
        k = src[p] | src[p + 1] << 8; p += 2
        for b in src[p:p + k]:
            st = [b]
            while st:
                b = st.pop()
                if left[b] == b:
                    out.append(b)
                else:
                    st.append(right[b]); st.append(left[b])
        p += k
    return bytes(out)


def unpack(b):
    if b[:4] == b'BPE ':
        c, u = struct.unpack('<II', b[8:16])
        return unbpe(b[16:16 + c], u)
    return zlib.decompress(b[16:]) if b[:4] == b'ZLIB' else b


def find(folder, rel):
    p = os.path.join(folder, *rel.split('/'))
    return p if os.path.exists(p) else None


def main(folder, out):
    text = open(os.path.join(folder, 'moves.txt')).read()
    pairs = [tuple(map(int, m)) for m in re.findall(r'^\s*(\d+)\s+(\d+)', text, re.M)]
    ids = {i for p in pairs for i in p}
    print('%d moves in moves.txt' % len(pairs))
    seen, log = {}, []
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('moves.txt', text)
        for i in range(10):
            f = find(folder, 'pac/mot%02d.pac' % i)
            if not f or not os.path.getsize(f):
                continue
            with open(f, 'rb') as h, mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ) as d:
                n = 0
                for g, e, off, size in entries(d):
                    if g not in MOTION:
                        continue
                    for bank, bo, bs in pach(d, off, size):
                        for slot, so, ss in pach(d, bo, bs):
                            recs = pach(d, so, ss)
                            for mid, ro, rs in recs:
                                if mid not in ids:
                                    continue
                                raw = bytes(d[ro:ro + rs])
                                key = (mid, zlib.crc32(raw), rs)
                                if key not in seen:
                                    seen[key] = 'motion/%d_%d.bin' % (mid, len(seen))
                                    z.writestr(seen[key], raw)
                                log.append('mot%02d %s %s bank %d slot %d id %d place %d of %d size %d %s' % (
                                    i, g, e, bank, slot, mid, [r[0] for r in recs].index(mid), len(recs), rs, seen[key]))
                                n += 1
                print('mot%02d.pac: %d records' % (i, n))
        for rel, g, e in (('pac/m3.pac', 'MDAT', 'PRM'), ('pac/misc.pac', 'MOVS', 'WAZE')):
            f = find(folder, rel)
            if not f:
                print('missing: ' + rel)
                continue
            d = open(f, 'rb').read()
            for gg, ee, off, size in entries(d):
                if (gg, ee) == (g, e):
                    z.writestr('%s_%s.bin' % (g, e), d[off:off + size])
                    print('%s: %s %s, %d bytes' % (rel, g, e, size))
        f = find(folder, 'pac/menu/mvMot.pac')
        if f:
            d = open(f, 'rb').read()
            for g, e, off, size in entries(d):
                if (g, e) == ('MTDA', 'WAZA'):
                    u, n = unpack(d[off:off + size]), 0
                    for mid, ro, rs in pach(u, 0, len(u)):
                        if mid in ids:
                            z.writestr('script/%d.bin' % mid, u[ro:ro + rs])
                            n += 1
                    print('mvMot.pac: %d scripts' % n)
        for fn in sorted(os.listdir(folder)):
            if fn.lower().startswith('plist360') or fn == 'roster.txt':
                z.write(os.path.join(folder, fn), fn)
        z.writestr('records.txt', '\n'.join(log) + '\n')
    missing = sorted(i for i in ids if not any(k[0] == i for k in seen))
    if missing:
        print('no motion record found for: ' + ' '.join(map(str, missing)))
    print('%s: %.1f MB' % (out, os.path.getsize(out) / 1e6))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
