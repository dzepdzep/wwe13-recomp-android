"""World joint positions of a JBOY skeleton (R = Rz Ry Rx, row vectors, world = local * parent)."""
import sys, struct, math
def rot(e):
    cx, sx, cy, sy, cz, sz = math.cos(e[0]), math.sin(e[0]), math.cos(e[1]), math.sin(e[1]), math.cos(e[2]), math.sin(e[2])
    Rx = [[1,0,0],[0,cx,sx],[0,-sx,cx]]; Ry = [[cy,0,-sy],[0,1,0],[sy,0,cy]]; Rz = [[cz,sz,0],[-sz,cz,0],[0,0,1]]
    mul = lambda A, B: [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(mul(Rx, Ry), Rz)  # row-vector form of Rz*Ry*Rx
def load(path):
    d = open(path, 'rb').read(); B = 8
    u32 = lambda o: struct.unpack('>I', d[B+o:B+o+4])[0]
    nn, nt = u32(0x18), u32(0x20)
    nodes = []
    for i in range(nn):
        n = B + nt + 80 * i
        name = d[n:n+16].split(b'\0')[0].decode('latin1')
        t = struct.unpack('>3f', d[n+16:n+28]); e = struct.unpack('>3f', d[n+32:n+44]); par = struct.unpack('>i', d[n+48:n+52])[0]
        R = rot(e)
        if 0 <= par < i:
            PR, PT = nodes[par][2], nodes[par][3]
            WR = [[sum(R[a][k]*PR[k][b] for k in range(3)) for b in range(3)] for a in range(3)]
            WT = [sum(t[k]*PR[k][b] for k in range(3)) + PT[b] for b in range(3)]
        else:
            WR, WT = R, list(t)
        nodes.append((name, par, WR, WT))
    return nodes
if __name__ == '__main__':
    want = sys.argv[2].split(',')
    for name, par, WR, WT in load(sys.argv[1]):
        if name in want: print('%-16s (%8.3f %8.3f %8.3f)' % (name, *WT))
