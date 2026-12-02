#!/usr/bin/env python3
"""Commentary for a mod's new moves: each new move gets its base move's commentary rows in pac/sound.pac.

  python3 commentary.py <game pac/sound.pac> <waze.bin> <mod moves.txt> <out sound.pac> [--named=ID,...] [--no-named=ID,...]

sound.pac (personal modding tool for the user's own disc): XCTD -> EPK8 SOND/DUPL -> PACH parts, each a 'ZLIB' blob
(<4s I I I>: magic, 0x1230, compressed size, uncompressed size, then a zlib stream). Part 300 is a PACH of the commentary
tables; two of them name moves:
  entry 17 (little-endian), the moves' commentary groups (which generic calls fit a move): header (6, count, groups, 0),
           then count rows of 32 bytes (u32 move id, bit 31 a flag; a 224-bit group mask), sorted by id & 0xffff.
  entry 12 (big-endian), the commentary argument lists: header (9, 0x10, size after the header, size / 4), a table of
           (offset from byte 16, count) pairs ending in (0, 0), then each list followed by a zero word. List 41 holds the
           named calls: rows of (move id, superstar id or 0, call hash), sorted by move id.
A new move (moves.txt: "<new id> <base id>  # name") gets a copy of the base's entry 17 row. It gets the base's list 41 rows
of superstar 0 too (the base's name said out loud) only when the call fits: the base's last name word (its number dropped,
"Neckbreaker 8" -> "neckbreaker") appears in the new move's name, or the id is in --named; --no-named turns one off.
Superstar-specific rows are never copied. Everything else in sound.pac is kept byte for byte.
"""
import os, re, struct, sys, zlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pac'))
from pactool import load, epk8_entries  # noqa: E402

NAMED_LIST = 41


def waze_names(path):
    w = open(path, 'rb').read()
    n = struct.unpack('<I', w[4:8])[0]
    names = {}
    for i in range(n):
        r = w[336 + 160 * i:336 + 160 * (i + 1)]
        names.setdefault(struct.unpack('<H', r[152:154])[0], r[24:88].split(b'\0')[0].decode('latin1'))
    return names


def read_moves(path):
    out = []
    for line in open(path, encoding='utf-8', errors='replace'):
        body, _, note = line.partition('#')
        if not body.strip():
            continue
        new, base = (int(x) for x in body.split()[:2])
        out.append((new, base, note.split('(')[0].strip()))
    return out


def pach_split(blob):
    cnt = struct.unpack('<I', blob[4:8])[0]
    ents = [struct.unpack('<III', blob[8 + 12 * i:20 + 12 * i]) for i in range(cnt)]
    base = 8 + 12 * cnt
    return [(eid, blob[base + off:base + off + size]) for eid, off, size in ents]


def pach_join(parts):
    hdr = bytearray(b'PACH' + struct.pack('<I', len(parts)))
    body = bytearray()
    offs = []
    for pid, b in parts:
        offs.append((pid, len(body), len(b)))
        body += b
        body += b'\0' * (-len(body) % 4)
    for pid, o, n in offs:
        hdr += struct.pack('<III', pid, o, n)
    return bytes(hdr + body)


def unzlib(blob):
    magic, a, csz, usz = struct.unpack('<4sIII', blob[:16])
    assert magic == b'ZLIB', magic
    d = zlib.decompress(blob[16:16 + csz])
    assert len(d) == usz
    return d, a


def rezlib(data, a):
    c = zlib.compress(data, 9)
    return struct.pack('<4sIII', b'ZLIB', a, len(c), len(data)) + c


def head_word(name):
    words = [w for w in re.split(r'[^a-z]+', name.lower()) if w]
    return words[-1] if words else ''


def patch_groups(e17, adds):
    """entry 17: rows for (new id <- base id)."""
    _six, cnt, ngroups, z = struct.unpack('<IIII', e17[:16])
    rows = [bytearray(e17[16 + 32 * i:48 + 32 * i]) for i in range(cnt)]
    have = {struct.unpack('<I', r[:4])[0] & 0xffff: r for r in rows}
    done = []
    for new, base in adds:
        if new in have or base not in have:
            continue
        r = bytearray(have[base])
        flag = struct.unpack('<I', r[:4])[0] & 0x80000000
        r[:4] = struct.pack('<I', new | flag)
        rows.append(r)
        have[new] = r
        done.append(new)
    rows.sort(key=lambda r: struct.unpack('<I', r[:4])[0] & 0xffff)
    tail = e17[16 + 32 * cnt:]
    return struct.pack('<IIII', _six, len(rows), ngroups, z) + b''.join(rows) + tail, done


def patch_named(e12, adds):
    """entry 12, list 41: superstar-0 rows of each base under the new id."""
    t, hs, size, words = struct.unpack('>4I', e12[:16])
    assert t == 9 and hs == 0x10 and size == len(e12) - 16, (t, hs, size, len(e12))
    body = e12[16:]
    n = struct.unpack('>I', body[:4])[0] // 8  # the first list starts right after the table
    table = [struct.unpack('>II', body[8 * i:8 * i + 8]) for i in range(n)]
    assert table[-1] == (0, 0)
    off, cnt = table[NAMED_LIST]
    rows = [struct.unpack('>III', body[off + 12 * i:off + 12 * i + 12]) for i in range(cnt)]
    assert body[off + 12 * cnt:off + 12 * cnt + 4] == b'\0\0\0\0'
    have = {r[0] for r in rows}
    new_rows = []
    for new, base in adds:
        if new in have:
            continue
        new_rows += [(new, 0, h) for mid, sub, h in rows if mid == base and sub == 0]
    if not new_rows:
        return e12, []
    rows = sorted(rows + new_rows, key=lambda r: (r[0], r[1]))
    grow = 12 * len(new_rows)
    blob = b''.join(struct.pack('>III', *r) for r in rows)
    body = bytearray(body[:off] + blob + body[off + 12 * cnt:])
    for i, (o, c) in enumerate(table[:-1]):
        if i == NAMED_LIST:
            c = len(rows)
        elif o > off:
            o += grow
        body[8 * i:8 * i + 8] = struct.pack('>II', o, c)
    size = len(body)
    return struct.pack('>4I', t, hs, size, size // 4) + bytes(body), sorted({r[0] for r in new_rows})


def rebuild_epk8(d, entry_blobs):
    """The EPK8 with each entry's blob from entry_blobs (same order as the directory); header and directory kept."""
    ents = list(epk8_entries(d))
    out = bytearray(d[:0x4000])
    data = bytearray()
    for (group, name, off, size, gkind, gi), blob in zip(ents, entry_blobs):
        data += b'\0' * (-len(data) % 0x800)
        new_off = len(data)
        data += blob
        # the directory row: name (4 or 8 chars) then u32 offset (0x800 units), u32 size (0x100 units); find it by its old values
        old = struct.pack('<II', (off - 0x4000) // 0x800, size // 0x100)
        at = out.find(old, gi)
        assert at > 0
        out[at:at + 8] = struct.pack('<II', new_off // 0x800, (len(blob) + 0xFF) // 0x100)
    data += b'\0' * (-len(data) % 0x800)
    out[8:12] = struct.pack('<I', len(data))
    return bytes(out + data)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--') and '=' in a)
    if len(args) != 4:
        raise SystemExit(__doc__)
    sound, waze, moves_txt, out = args
    force = {int(x) for x in opts.get('named', '').split(',') if x}
    never = {int(x) for x in opts.get('no-named', '').split(',') if x}
    names = waze_names(waze)
    moves = read_moves(moves_txt)
    d = load(sound)
    ents = list(epk8_entries(d))
    blobs = [d[off:off + size] for _g, _n, off, size, _k, _gi in ents]
    k = next(i for i, e in enumerate(ents) if e[0] == 'SOND' and e[1] == 'DUPL')
    parts = pach_split(blobs[k])
    pi = next(i for i, (pid, _) in enumerate(parts) if pid == 300)
    p300, zflag = unzlib(parts[pi][1])
    tables = dict(pach_split(p300))
    named = []
    for new, base, nm in moves:
        word = head_word(names.get(base, ''))
        if new in never:
            continue
        if new in force or (word and re.search(r'\b%s' % re.escape(word), nm.lower())):
            named.append((new, base))
    tables[17], grouped = patch_groups(tables[17], [(n, b) for n, b, _ in moves])
    tables[12], called = patch_named(tables[12], named)
    p300 = pach_join([(eid, tables[eid]) for eid, _ in pach_split(p300)])
    parts[pi] = (300, rezlib(p300, zflag))
    blobs[k] = pach_join(parts)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, 'wb').write(rebuild_epk8(d, blobs))
    for new, base, nm in moves:
        what = []
        if new in grouped:
            what.append('calls of %s' % names.get(base, base))
        if new in called:
            what.append('named as %s' % names.get(base, base))
        print('commentary %d %s: %s' % (new, nm, ', '.join(what) if what else 'none (base %d has no rows, or the id has its own)' % base))
    print('wrote', out)


if __name__ == '__main__':
    main()
