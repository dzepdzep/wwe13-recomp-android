"""JBOY models: read WWE '13 (184-byte mesh records, 4 streams) and SvR 2009 (180-byte records, 3 streams) into one form,
write WWE '13's. Layout: game/k14rdr/src/assets/jboy.h (Jarrod, BSD 3-Clause) + docs/CHARACTER_MODS.md section 6."""
import struct

def be32(d, o): return struct.unpack('>I', d[o:o+4])[0]

class Mesh:
    pass

class Model:
    pass

def read(d):
    assert d[:4] == b'JBOY'
    B = 8; body = be32(d, 4); b = d[B:B+body]
    u = lambda o: be32(b, o)
    m = Model()
    m.w13 = u(0) == 0x10
    rs = 0xB8 if m.w13 else 0xB4
    m.hdr = [u(o) for o in range(0, 0x40, 4)]
    nm, nn, nt, ntab, ttab, stab, sc = u(0x10), u(0x18), u(0x1c), u(0x20), u(0x24), u(0x28), u(0x2c)
    m.nodes = [b[ntab+80*i:ntab+80*i+80] for i in range(nn)]
    m.textures = [b[ttab+16*i:ttab+16*i+16] for i in range(nt)]
    m.second = [b[stab+32*i:stab+32*i+32] for i in range(sc)]
    m.meshes = []
    for i in range(nm):
        r = 0x40 + rs * i
        w = list(struct.unpack('>%dI' % (rs // 4), b[r:r+rs]))
        me = Mesh()
        ns = 4 if m.w13 else 3
        me.vc, me.w1, me.npal = w[0], w[1], w[2]
        me.pal = w[3:3+20]
        me.infl, me.w24, me.w25 = w[23], w[24], w[25]
        so = w[26:26+ns]
        k = 26 + ns
        me.wstreams = w[k]; k += 1
        me.material = b[r+4*k:r+4*k+16]; k += 4
        me.w_m0, me.w_m1, pc, pl, ib = w[k], w[k+1], w[k+2], w[k+3], w[k+4]; k += 5
        me.vc2, me.w_z = w[k], w[k+1]; k += 2
        me.sphere = b[r+4*k:r+4*k+16]
        vc, nI = me.vc, me.infl
        me.s0 = b[so[0]+4:so[0]+4+28*vc]
        me.s1 = b[so[1]:so[1]+8*nI*vc]
        me.s2 = b[so[2]:so[2]+8*vc]
        me.s3 = b[so[3]:so[3]+12*vc] if m.w13 else None
        me.prim = struct.unpack('<I' if m.w13 else '>I', b[ib:ib+4])[0]
        cnt = be32(b, ib + 4)
        me.idx = b[ib+12:ib+12+2*cnt]
        offs = [be32(b, pl + 4*j) for j in range(pc)]
        me.params = []
        for o in offs:
            ts = be32(b, o + 16)
            me.params.append(b[o:o + (ts & 0xffff)])
        me.layout = dict(params=pl, s0=so[0], s1=so[1], s2=so[2], s3=so[3] if m.w13 else None, idx=ib)
        m.meshes.append(me)
    m.tail = d[B+body:]
    return m

def pof0(relocs):
    out = bytearray(); at = 0
    for o in sorted(relocs):
        v = (o - at) // 4; at = o
        if v < 0x40: out.append(0x40 | v)
        elif v < 0x4000: out += bytes((0x80 | (v >> 8), v & 0xff))
        else: out += bytes((0xC0 | (v >> 24), (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff))
    while len(out) % 4: out.append(0)
    return b'POF0' + struct.pack('>I', len(out)) + bytes(out)

def write(m, align=None):
    """WWE '13 JBOY. `align`: block alignments (dict) - defaults chosen to reproduce the game's own files."""
    A = dict(params=4, s0=4, s1=4, s2=4, s3=4, idx=4, nodes=16, tex=16, second=16, end=16)
    if align: A.update(align)
    b = bytearray(0x40 + 0xB8 * len(m.meshes)); relocs = set()
    def put(o, v, reloc=False):
        struct.pack_into('>I', b, o, v)
        if reloc: relocs.add(o)
    def pad(a):
        while len(b) % a: b.append(0)
    recs = []
    for i, me in enumerate(m.meshes):
        pad(A['params']); pl = len(b)
        b += bytes(4 * len(me.params))
        for j, p in enumerate(me.params):
            put(pl + 4*j, len(b), True); b += p
        pad(A['s0']); s0 = len(b); b += bytes(4); put(s0, s0 + 4, True); b += me.s0
        pad(A['s1']); s1 = len(b); b += me.s1
        pad(A['s2']); s2 = len(b); b += me.s2
        pad(A['s3']); s3 = len(b); b += me.s3
        pad(A['idx']); ib = len(b)
        b += struct.pack('<I', me.prim) + struct.pack('>I', len(me.idx) // 2) + bytes(4); put(ib + 8, ib + 12, True); b += me.idx
        recs.append((pl, s0, s1, s2, s3, ib))
    pad(A['nodes']); ntab = len(b); b += b''.join(m.nodes)
    pad(A['tex']); ttab = len(b); b += b''.join(m.textures)
    pad(A['second']); stab = len(b); b += b''.join(m.second)
    pad(A['end'])
    for i, (me, (pl, s0, s1, s2, s3, ib)) in enumerate(zip(m.meshes, recs)):
        r = 0x40 + 0xB8 * i
        w = [me.vc, me.w1, me.npal] + list(me.pal) + [me.infl, me.w24, me.w25, s0, s1, s2, s3, me.wstreams]
        for k, v in enumerate(w): put(r + 4*k, v, reloc=(26 <= k <= 29))
        b[r+0x7C:r+0x8C] = me.material
        for k, v in enumerate([me.w_m0, me.w_m1, len(me.params), pl, ib, me.vc2, me.w_z]):
            put(r + 0x8C + 4*k, v, reloc=(k in (3, 4)))
        b[r+0xA8:r+0xB8] = me.sphere
    hdr = list(m.hdr); hdr[0] = 0x10; hdr[1] = len(b)
    hdr[4], hdr[5], hdr[6], hdr[7] = len(m.meshes), 0x40, len(m.nodes), len(m.textures)
    hdr[8], hdr[9], hdr[10], hdr[11] = ntab, ttab, stab, len(m.second)
    for k, v in enumerate(hdr): put(4*k, v, reloc=(k in (5, 8, 9, 10)))
    return b'JBOY' + struct.pack('>I', len(b)) + bytes(b) + pof0(relocs)
