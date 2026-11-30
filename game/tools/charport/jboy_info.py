"""jboy_info.py <model> [nodes]: header, meshes, materials, nodes of a JBOY (layout from game/k14rdr/src/assets/jboy.h)."""
import sys, struct
d = open(sys.argv[1], 'rb').read()
assert d[:4] == b'JBOY', d[:4]
B = 8  # body start
u32 = lambda o: struct.unpack('>I', d[B+o:B+o+4])[0]
s16 = lambda o: d[B+o:B+o+16].split(b'\0')[0].decode('latin1')
hdr = [u32(o) for o in range(0, 0x40, 4)]
print('body size', hex(struct.unpack('>I', d[4:8])[0]), 'hdr', ' '.join('%x' % h for h in hdr))
nm, mt, nn, nt, ntab, ttab = u32(0x10), u32(0x14), u32(0x18), u32(0x1c), u32(0x20), u32(0x24)
print('meshes', nm, 'at', hex(mt), 'nodes', nn, 'at', hex(ntab), 'textures', nt, 'at', hex(ttab), 'second', hex(u32(0x28)), u32(0x2c))
print('texture names:', [s16(ttab + 16*i) for i in range(nt)])
tot_v = 0
for i in range(nm):
    r = mt + 0xB8 * i
    vc, pc = u32(r), u32(r + 8)
    tot_v += vc
    mat = s16(r + 0x7C)
    ib = u32(r + 0x9C)
    s = [u32(r + o) for o in (0x68, 0x6C, 0x70, 0x74)]
    print('  mesh %2d v=%5d pal=%2d mat=%-22s streams=%s idx@%x' % (i, vc, pc, mat, ' '.join('%x' % x for x in s), ib))
print('total vertices', tot_v)
if len(sys.argv) > 2:
    for i in range(nn):
        r = ntab + 80 * i
        t = struct.unpack('>3f', d[B+r+16:B+r+28]); par = struct.unpack('>i', d[B+r+48:B+r+52])[0]
        print('  node %3d %-16s parent %3d t=(%.3f %.3f %.3f)' % (i, s16(r), par, *t))
