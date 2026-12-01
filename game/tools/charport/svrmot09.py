"""svrmot09.py: SvR 2009 motion records (pac/m.pac) -> per-bone keys. Our reading of the format (docs/CHARACTER_MODS.md
section 9); nothing from the game is kept.

A block of m.pac (one PACH entry): a 0x100-byte table, u32 count at 0x100, then 16-byte entries (u8 part, u8 variant,
u16 motion id = move id, u32 offset from the table end, u32 frames, u32 0), then the records.

A record is a stream of frames:
  byte < 0x60          : that many empty frames
  byte H >= 0x60       : one frame's block of H - 0x5f bytes (H included). Inside:
      byte >= 0x80     : an event group of (byte - 0x7f) bytes (sounds, faces, props ...; skipped here)
      0x7d dt          : full key: root position (3 LE floats, mm, Y down), then all 48 values
      0x50 + dt        : masked key: root position, a 24-bit bone mask (LE), the masked bones' values
      0x7a dt          : the same with dt in its own byte
      0x7f dt          : root position only
      bone dt values   : one bone's key (bone < 21)
Values are LE s16 angles (pi / 32768) about the bone's axes (AXES); a key's dt = the frames until that bone's next key minus
one. Frames are 30 fps (the game counts 2 ticks a frame).
The 21 animated bones and their value counts are BONES below.
"""
import struct
import sys

BONES = [('root', 3), ('koshi', 3), ('mune', 3), ('kubi', 2), ('atama', 3),
         ('A_sakotsu', 2), ('A_ninoude', 3), ('A_kote', 2), ('A_te', 2),
         ('B_sakotsu', 2), ('B_ninoude', 3), ('B_kote', 2), ('B_te', 2),
         ('C_momo', 3), ('C_sune', 1), ('C_ashi', 3), ('C_tsumasaki', 1),
         ('D_momo', 3), ('D_sune', 1), ('D_ashi', 3), ('D_tsumasaki', 1)]
DOF = [d for _, d in BONES]
# Which local axes the values turn about (x=0, y=1, z=2), in order; the rotation is Rx Ry Rz (row vectors) over the axes
# present. From the game's own per-bone type table (a bit mask: 1 x, 2 y, 4 z; 8 = one-byte values in the other packing):
# neck, collarbones and wrists turn about y and z, elbows about x and y, knees and toes about y.
AXES = [(0, 1, 2) if d == 3 else (1,) if d == 1 else (0, 1) if bn.endswith('kote') else (1, 2) for bn, d in BONES]
NB = len(BONES)


class Motion:
    def __init__(self):
        self.keys = [[] for _ in range(NB)]  # per bone: [(frame, (values...), dt)]
        self.root = []                       # [(frame, (x, y, z), dt)]
        self.events = []                     # [(frame, bytes)]
        self.frames = 0
        self.unknown = []                    # [(offset, byte)] where the grammar did not fit


def _vals(b, o, n):
    return struct.unpack_from('<%dh' % n, b, o)


def parse(b):
    m = Motion()
    p, f = 0, 0
    while p < len(b):
        h = b[p]
        if h < 0x60:
            f += h
            p += 1
            continue
        end = p + h - 0x5f
        q = p + 1
        try:
            q = _block(b, q, end, f, m)
        except (struct.error, IndexError):
            m.unknown.append((q, 'truncated'))
        if q != end:
            m.unknown.append((q, 'block end %d != %d' % (q, end)))
        p = end
        f += 1
    m.frames = f
    return m


def _block(b, q, end, f, m):
    if True:
        while q < end:
            c = b[q]
            if c >= 0x80:
                m.events.append((f, b[q + 1:q + c - 0x7f]))
                q += c - 0x7f
            elif c == 0x7f:
                m.root.append((f, struct.unpack_from('<3f', b, q + 2), b[q + 1]))
                q += 14
            elif c == 0x7d:
                dt = b[q + 1]
                m.root.append((f, struct.unpack_from('<3f', b, q + 2), dt))
                q += 14
                for i in range(NB):
                    m.keys[i].append((f, _vals(b, q, DOF[i]), dt))
                    q += 2 * DOF[i]
            elif 0x50 <= c <= 0x5f or c == 0x7a:
                if c == 0x7a:
                    dt = b[q + 1]
                    q += 2
                else:
                    dt = c & 15
                    q += 1
                m.root.append((f, struct.unpack_from('<3f', b, q), dt))
                mask = b[q + 12] | b[q + 13] << 8 | b[q + 14] << 16
                q += 15
                for i in range(NB):
                    if mask >> i & 1:
                        m.keys[i].append((f, _vals(b, q, DOF[i]), dt))
                        q += 2 * DOF[i]
            elif c < NB:
                m.keys[c].append((f, _vals(b, q + 2, DOF[c]), b[q + 1]))
                q += 2 + 2 * DOF[c]
            else:
                m.unknown.append((q, c))
                break
    return q


def block_index(blk):
    """[(part, variant, motion id, record bytes, frames)] of one m.pac block."""
    n = struct.unpack_from('<I', blk, 0x100)[0]
    ents = [struct.unpack_from('<BBHIII', blk, 0x104 + 16 * i) for i in range(n)]
    data0 = 0x104 + 16 * n
    out = []
    for k, e in enumerate(ents):
        end = ents[k + 1][3] if k + 1 < n else len(blk) - data0
        out.append((e[0], e[1], e[2], blk[data0 + e[3]:data0 + end], e[4]))
    return out


def sample(keys, frame):
    """Linear interpolation between a bone's keys (values as floats); before the first / after the last: held."""
    if not keys:
        return None
    if frame <= keys[0][0]:
        return [float(v) for v in keys[0][1]]
    for (f0, v0, _), (f1, v1, _) in zip(keys, keys[1:]):
        if f0 <= frame <= f1:
            u = (frame - f0) / (f1 - f0) if f1 > f0 else 0.0
            # angles wrap at +-32768 (+-pi): go the short way, as the game does
            return [a + ((c - a + 32768) % 65536 - 32768) * u for a, c in zip(v0, v1)]
    return [float(v) for v in keys[-1][1]]


if __name__ == '__main__':
    blk = open(sys.argv[1], 'rb').read()
    want = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for part, var, mid, rec, frames in block_index(blk):
        if want is not None and mid != want:
            continue
        m = parse(rec)
        print(mid, 'part', part, 'var', var, 'frames', frames, 'parsed', m.frames, 'keys', sum(len(k) for k in m.keys),
              'unknown', m.unknown[:3])
