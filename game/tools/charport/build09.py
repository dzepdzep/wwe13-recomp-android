"""build09.py <WWE '13 template unpack dir (pactool unpack)> <id> <work dir> <attire>=<svr09 attire dir>,<body>[,hair=..][,piece=..][,mask=..] ...

Makes a pactool-packable folder for one superstar: per attire (02 ring, 04 entrance, ...) the WWE '13 template's attire of
the same number (else its first) with the body model, colour map, normal map and mask replaced by the source's, and the
template's own hair / pieces removed. Pack it afterwards with the owner's pactool (`pactool.py pack <work dir> chNNN.pac`),
which BPE-compresses every changed part.
"""
import copy
import json
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hairalpha  # noqa: E402
import jboy  # noqa: E402
import skin  # noqa: E402
import texpack  # noqa: E402

DROP = {10000, 20002}  # the template's hair and extra piece (its own look); the source's hair is added when converted


def src_textures(src_dir):
    out = {}
    for fn in os.listdir(src_dir):
        if fn.startswith('a.') or fn.startswith('b.'):
            t = texpack.read(open(os.path.join(src_dir, fn), 'rb').read())
            for name, dds, _ in t or []:
                out[name.lower()] = dds
    return out


def pick(tex, *suffixes):
    """The source's texture by name ending (Jeff: 1102_color / 1102_normal / 1102_ao; Matt: 1202color / 1202bump / 1202ao)."""
    for suffix in suffixes:
        for k, v in tex.items():
            if k.endswith(suffix) and not k.startswith('blood'):
                return v
    raise SystemExit('source has no *%s texture' % '/'.join(suffixes))


def flat_normal(n):
    """A flat tangent-space normal map (128, 128, 255), DXT5, n x n, no mipmaps."""
    from portraits import dds_header
    block = bytes((255, 255)) + bytes(6) + struct.pack('<HHI', (16 << 11) | (32 << 5) | 31, (16 << 11) | (32 << 5) | 31, 0)
    return dds_header(n, n) + block * ((n // 4) * (n // 4))


def main(tmpl_dir, cid, work, specs):
    if os.path.exists(work):
        shutil.rmtree(work)
    man = json.load(open(os.path.join(tmpl_dir, 'manifest.json')))
    g = man['groups'][0]
    tdir = os.path.join(tmpl_dir, '00_%s' % g['tag'])
    out_entries = []
    for attire, (src_dir, body, extra) in specs:
        te = next((e for e in g['entries'] if e['name'].endswith(attire)), g['entries'][0])
        e = copy.deepcopy(te)
        e['name'] = '000%d%s' % (cid, attire)
        new = os.path.join(work, '00_%s' % g['tag'], e['name'])
        shutil.copytree(os.path.join(tdir, te['name']), new)
        e['parts'] = [p for p in e['parts'] if p[0] not in DROP]
        shutil.copy(body, os.path.join(new, '0000.model'))
        for key, pid in (('hair', 10000), ('piece', 20002)):  # converted pieces in the template's slots
            if key in extra:
                fn = '%d.model' % pid
                shutil.copy(extra[key], os.path.join(new, fn))
                e['parts'] = [p for p in e['parts'] if p[0] != pid] + [[pid, fn]]
        e['parts'].sort(key=lambda p: p[0])
        tex = src_textures(src_dir)
        colour, normal, ao = pick(tex, 'color'), pick(tex, 'normal', 'bump'), pick(tex, 'ao')
        if 'hair' in extra:  # (the hair's opacity: hairalpha.py)
            normal = hairalpha.hair_alpha(normal, colour, [jboy.read(open(f, 'rb').read()) for f in (body, extra['hair'])])
        normal, _ = skin.gloss(normal, [jboy.read(open(f, 'rb').read()) for f in [body] + [extra[k] for k in ('hair', 'piece') if k in extra]])
        mask = open(extra['mask'], 'rb').read() if 'mask' in extra else ao  # maskgen.py's region mask (AO: eyes glow)
        flat = flat_normal(256)
        for fn, swap in (('0010.bin', {'normal': normal, 'mask': mask, 'wrinkles_n': flat}), ('0012.bin', {'color': colour})):
            p = os.path.join(new, fn)
            d = open(p, 'rb').read()
            t = texpack.read(d)
            t2 = [(n, swap.get(n.lower(), b)) for n, b, _ in t]
            open(p, 'wb').write(texpack.build(t2, d[:16]))
        # Mask1-3 (parts 13-15, A4R4G4B4 2048x1024): mostly zero, marks drawn on the template's UV layout: blanked
        for pid in (13, 14, 15):
            fn = next((f for i, f in e['parts'] if i == pid), None)
            if fn:
                p = os.path.join(new, fn)
                d = open(p, 'rb').read()
                t = texpack.read(d)
                if t:
                    open(p, 'wb').write(texpack.build([(n, b[:128] + bytes(len(b) - 128)) for n, b, _ in t], d[:16]))
        print('entry', e['name'], 'from template', te['name'], 'parts', [p[0] for p in e['parts']])
        out_entries.append(e)
    g['entries'] = out_entries
    man['groups'] = [g]
    json.dump(man, open(os.path.join(work, 'manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    specs = []
    for s in sys.argv[4:]:
        attire, rest = s.split('=', 1)
        fields = rest.split(',')  # <src dir>,<body>[,hair=<model>][,piece=<model>][,mask=<dds>]
        extra = dict(f.split('=', 1) for f in fields[2:])
        specs.append((attire, (fields[0], fields[1], extra)))
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], specs)
