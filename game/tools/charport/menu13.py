"""menu13.py <pactool ptools dir> <WWE '13 menuHD unpack dir> <work dir> <id>=<portraits dir> ...

Adds converted superstars' select pictures to an unpacked WWE '13 menuHD.pac (pactool unpack): SSFA / SSFB / SSFC/<id 4
digits> (BPE-wrapped DDS, the game's own form) and the 64x64 grid face into MENU/SSFD's inner PACH. Pack the work dir with
pactool afterwards. (The same changes as game/tools/k14port's menu_with, for portraits made by portraits.py.)
"""
import json
import os
import shutil
import struct
import sys


def pach_parse(b):
    assert b[:4] == b'PACH'
    n = struct.unpack('<I', b[4:8])[0]
    base = 8 + 12 * n
    return [(i, b[base + o:base + o + s]) for i, o, s in (struct.unpack('<III', b[8 + 12 * k:20 + 12 * k]) for k in range(n))]


def pach_build(parts, align=16):
    """Entries keyed by id, data aligned to `align` bytes of the file (WWE '13's SSFD inner PACH: offsets from the data base,
    each entry starting 16-aligned in the file)."""
    parts = sorted(parts)
    base = 8 + 12 * len(parts)
    head, data = bytearray(b'PACH' + struct.pack('<I', len(parts))), bytearray()
    for i, b in parts:
        data += bytes(-(base + len(data)) % align)
        head += struct.pack('<III', i, len(data), len(b))
        data += b
    return bytes(head + data)


def main(ptools, src, work, adds):
    sys.path.insert(0, ptools)
    from bpec import bpe_wrap_c  # the owner's BPE compressor (pactool's)
    if os.path.exists(work):
        shutil.rmtree(work)
    shutil.copytree(src, work)
    man = json.load(open(os.path.join(work, 'manifest.json')))
    groups = {g['tag']: (gi, g) for gi, g in enumerate(man['groups'])}
    # roundtrip check of the inner PACH writer on the game's own SSFD first
    gi, g = groups['MENU']
    ssfd = os.path.join(work, '%02d_MENU' % gi, 'SSFD', '0000.pach')
    inner = open(ssfd, 'rb').read()
    icons = dict(pach_parse(inner))
    assert pach_build(list(icons.items())) == inner, 'SSFD inner PACH writer does not reproduce the original'
    for cid, pdir in adds:
        name = '%04d' % cid
        for tag, fn in (('SSFA', 'SSFA.dds'), ('SSFB', 'SSFB.dds'), ('SSFC', 'SSFC.dds')):
            gi, g = groups[tag]
            g['entries'] = [e for e in g['entries'] if e['name'] != name]
            g['entries'].append({'name': name, 'type': 'raw', 'file': 'raw.bpe'})
            g['entries'].sort(key=lambda e: e['name'])
            d = os.path.join(work, '%02d_%s' % (gi, tag), name)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, 'raw.bpe'), 'wb').write(bpe_wrap_c(open(os.path.join(pdir, fn), 'rb').read()))
        icons[cid] = open(os.path.join(pdir, 'icon.dds'), 'rb').read()
        print('added', name, 'renders + grid face')
    open(ssfd, 'wb').write(pach_build(list(icons.items())))
    json.dump(man, open(os.path.join(work, 'manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    adds = []
    for s in sys.argv[4:]:
        cid, pdir = s.split('=', 1)
        adds.append((int(cid), pdir))
    main(sys.argv[1], sys.argv[2], sys.argv[3], adds)
