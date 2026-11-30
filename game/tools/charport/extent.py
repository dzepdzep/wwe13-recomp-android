import sys, struct
for path in sys.argv[1:]:
    d = open(path, 'rb').read(); B = 8
    u32 = lambda o: struct.unpack('>I', d[B+o:B+o+4])[0]
    size = 0xB8 if u32(0) == 0x10 else 0xB4
    lo, hi = [1e9]*3, [-1e9]*3
    for mi in range(u32(0x10)):
        r = 0x40 + size * mi
        vc, s0 = u32(r), u32(r + 0x68)
        for v in range(vc):
            p = struct.unpack('>3f', d[B+s0+4+28*v:B+s0+4+28*v+12])
            for k in range(3): lo[k] = min(lo[k], p[k]); hi[k] = max(hi[k], p[k])
    print(path.split('/')[-1], 'min', ['%.2f' % x for x in lo], 'max', ['%.2f' % x for x in hi], 'size', ['%.2f' % (b - a) for a, b in zip(lo, hi)])
