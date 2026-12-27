#!/usr/bin/env python3
"""shine.py <chNNN.pac> [<new chNNN.pac>] [--hair 2] [--cloth 0.35]

The shine of a wrestler made by charport.py. convert09.py gives hair and clothing the WWE '13 template wrestler's material
parameters, his highlights included: Matt Hardy's strands lit up olive / white, Jeff's tank top looked like wet leather
(Flip 2, 2026-12-26). This multiplies the highlight strength of the hair (yCh_Aniso_trans: g_f4SpeCol1 / g_f4SpeCol2) and of the
clothing (yCh_gear: g_fSpecLev / g_fSpecLvBase); skin, eyes, textures and shapes stay. Without a new file name it only prints the
values. Always start from the ORIGINAL file: the factors multiply. Files converted since 2026-12-27 have them already
(convert09.py): only older ones need this, and hairalpha.py after it. Needs nothing but Python 3 and this one file.

Only the BPE blocks that hold a changed value are packed again; every other byte is the old file's.
"""
import argparse
import struct
import sys

HAIR = {'g_f4SpeCol1': 3, 'g_f4SpeCol2': 3}          # name -> how many of its floats (w is the texture tiling)
CLOTH = {'g_fSpecLev': 1, 'g_fSpecLvBase': 1}
# (convert09.py uses these too.) Hair: x 2 goes with hairalpha.py, which sets the hair's shine mask to 0.15; together the 0.3 chosen on
# the Flip 2 (2026-12-27).
HAIR_FACTOR, CLOTH_FACTOR = 2.0, 0.35


# ---- BPE (game/tools/pac/bpe.py, bpec.py), block by block ----
def blocks(src, out_size):
    """[(packed bytes, plain bytes)] of a BPE stream."""
    out, p, total = [], 0, 0
    while p < len(src) and total < out_size:
        start = p
        left, right, c = list(range(256)), [0] * 256, 0
        while c < 256:
            count = src[p]; p += 1
            if count > 127:
                c += count - 127; count = 0
            if c == 256:
                break
            for _ in range(count + 1):
                left[c] = src[p]; p += 1
                if left[c] != c:
                    right[c] = src[p]; p += 1
                c += 1
        size = src[p] | src[p + 1] << 8; p += 2
        plain = bytearray()
        for b in src[p:p + size]:
            stack = [b]
            while stack:
                b = stack.pop()
                if left[b] == b:
                    plain.append(b)
                else:
                    stack.append(right[b]); stack.append(left[b])
        p += size
        total += len(plain)
        out.append((bytes(src[start:p]), bytes(plain)))
    return out


def pack_block(buf, threshold=3):
    left, right, buf = list(range(256)), [0] * 256, bytearray(buf)
    ever = set(buf)
    while True:
        counts = {}
        for i in range(len(buf) - 1):
            k = buf[i] << 8 | buf[i + 1]
            counts[k] = counts.get(k, 0) + 1
        free = next((c for c in range(256) if c not in ever), None)
        if not counts or free is None:
            break
        best = max(counts, key=counts.get)
        if counts[best] < threshold:
            break
        a, b, out, i = best >> 8, best & 255, bytearray(), 0
        while i < len(buf):
            if i + 1 < len(buf) and buf[i] == a and buf[i + 1] == b:
                out.append(free); i += 2
            else:
                out.append(buf[i]); i += 1
        buf = out
        left[free], right[free] = a, b
        ever.add(free)
    tab, c = bytearray(), 0

    def entry(k):
        tab.append(left[k])
        if left[k] != k:
            tab.append(right[k])
    while c < 256:
        r = 0
        if left[c] == c:
            while c + r < 256 and left[c + r] == c + r and r < 128:
                r += 1
            tab.append(r + 127); c += r
            if c == 256:
                break
            entry(c); c += 1
        else:
            while c + r < 256 and left[c + r] != c + r and r < 128:
                r += 1
            tab.append(r - 1)
            for k in range(c, c + r):
                entry(k)
            c += r
    return bytes(tab) + struct.pack('<H', len(buf)) + bytes(buf)


def unpack_part(raw):
    """(plain bytes, blocks or None)"""
    if raw[:4] != b'BPE ':
        return raw, None
    csz, usz = struct.unpack('<II', raw[8:16])
    bl = blocks(raw[16:16 + csz], usz)
    plain = b''.join(b for _, b in bl)
    if len(plain) != usz:
        raise SystemExit('a part does not unpack to its size (%d, not %d): nothing written' % (len(plain), usz))
    return plain, bl


def pack_part(raw, bl, new):
    if bl is None:
        return new
    out, at = bytearray(), 0
    for packed, plain in bl:
        now = new[at:at + len(plain)]
        out += packed if now == plain else pack_block(now)
        at += len(plain)
    return raw[:8] + struct.pack('<II', len(out), len(new)) + bytes(out)


# ---- the model (layout: jboy.py) ----
def name(b):
    return b[:16].split(b'\0')[0].decode('latin1')


def params(d):
    """(mesh number, material, parameter name, file offset of its floats, how many) of a JBOY."""
    u = lambda o: struct.unpack('>I', d[o:o + 4])[0]
    base, rec = 8, 0xB8 if u(8) == 0x10 else 0
    if not rec:
        raise SystemExit("not a WWE '13 model")
    for i in range(u(base + 0x10)):
        r = base + 0x40 + rec * i
        mat = name(d[r + 0x7C:r + 0x8C])
        n, lst = u(r + 0x94), u(r + 0x98)
        for j in range(n):
            po = base + u(base + lst + 4 * j)
            kind = u(po + 16) >> 16
            if kind in (0x0A, 0x0D):
                yield i, mat, name(d[po:po + 16]), po + 20, 1 if kind == 0x0A else 4


def patch(d, hair, cloth, show):
    out, changed, done = bytearray(d), 0, set()
    lines = {}
    for i, mat, pn, off, n in params(d):
        val = struct.unpack('>%df' % n, d[off:off + 4 * n])
        want, f = (HAIR, hair) if mat.startswith('yCh_Aniso') else (CLOTH, cloth) if mat.startswith('yCh_gear') else ({}, 1.0)
        text = '%s=%s' % (pn, ','.join('%.4g' % v for v in val))
        if pn in want and off not in done:
            done.add(off)
            k = min(n, want[pn])
            new = [v * f for v in val[:k]]
            if new != list(val[:k]):
                struct.pack_into('>%df' % k, out, off, *new)
                changed += 1
                text += '->' + ','.join('%.4g' % v for v in new)
        if pn in want or show:
            lines.setdefault((i, mat), []).append(text)
    for (i, mat), t in sorted(lines.items()):
        print('    mesh %d %s: %s' % (i, mat, '  '.join(t)))
    return bytes(out), changed


def rewrite(path, out_path, edit):
    """edit(entry name, {part id: plain bytes}) -> {part id: new plain bytes}; out_path None: nothing is written.
    Every entry keeps its place and size: the game takes both from plist360.arc, not from the pac (game/tools/pac/plist.py)."""
    d = open(path, 'rb').read()
    if d[:4] != b'EPK8':
        raise SystemExit('not an EPK8 file (a packed game file? this is for files made by charport.py)')
    head, data, p, total = bytearray(d[:0x4000]), bytearray(), 0x800, 0
    while p + 12 <= 0x4000 and head[p:p + 4].strip(b'\0'):
        count, kind = struct.unpack('<HH', head[p + 4:p + 8])
        p += 12
        nlen = 8 if kind & 1 else 4
        for _ in range(count * 4 // (nlen + 8)):
            ent = bytes(head[p:p + nlen]).decode('latin1').strip()
            off, size = struct.unpack('<II', head[p + nlen:p + nlen + 8])
            blob = d[0x4000 + off * 0x800:0x4000 + off * 0x800 + size * 0x100]
            if blob[:4] == b'PACH':
                n = struct.unpack('<I', blob[4:8])[0]
                b0, raws = 8 + 12 * n, []
                for k in range(n):
                    pid, o, s = struct.unpack('<III', blob[8 + 12 * k:20 + 12 * k])
                    raws.append((pid, blob[b0 + o:b0 + o + s]))
                un = {pid: unpack_part(raw) for pid, raw in raws if pid in (0, 10, 12, 20002) or 10000 <= pid < 11000}
                new = edit(ent, {pid: u[0] for pid, u in un.items()})
                if new:
                    hdr, body = bytearray(blob[:8]), bytearray()
                    for pid, raw in raws:
                        if pid in new:
                            raw = pack_part(raw, un[pid][1], new[pid])
                            if unpack_part(raw)[0] != new[pid]:
                                raise SystemExit('packing check failed: nothing written')
                        hdr += struct.pack('<III', pid, len(body), len(raw))
                        body += raw + bytes(-len(raw) % 4)
                    grown = len(hdr + body) - size * 0x100
                    if grown > 0:
                        raise SystemExit('%s: %d bytes too big for its place: nothing written' % (ent, grown))
                    blob = bytes(hdr + body) + bytes(-grown)
                    total += len(new)
            data += bytes(off * 0x800 - len(data))
            data += blob
            p += nlen + 8
    data += bytes(-len(data) % 0x800)
    data += d[0x4000 + len(data):]
    if out_path is None:
        return
    if not total:
        raise SystemExit('nothing to change: nothing written')
    struct.pack_into('<I', head, 8, len(data))
    open(out_path, 'wb').write(bytes(head + data))
    print('%s: %d part(s) changed, %d -> %d bytes' % (out_path, total, len(d), 0x4000 + len(data)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pac')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--hair', type=float, default=HAIR_FACTOR)
    ap.add_argument('--cloth', type=float, default=CLOTH_FACTOR)
    ap.add_argument('--all', action='store_true', help='print every number of every material')
    a = ap.parse_args()
    if a.out is None:
        a.hair = a.cloth = 1.0
    def edit(ent, parts):
        out = {}
        for pid, plain in parts.items():
            if plain[:4] == b'JBOY':
                print('  %s part %d' % (ent, pid))
                new, c = patch(plain, a.hair, a.cloth, a.all)
                if c:
                    out[pid] = new
        return out
    rewrite(a.pac, a.out, edit)


if __name__ == '__main__':
    main()
