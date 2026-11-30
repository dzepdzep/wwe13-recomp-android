"""yaf09.py <music1.yaf | music2.yaf> <entry> <out .wav>

SvR 2009's entrance music (sound/music1.yaf, music2.yaf; Yuke's SFAY container): u32 count at 0x18, the entry table's
offset at 0x28, then per entry (LE u32) size, offset, header offset. Every entry is a plain RIFF WAVE holding XMA (format
0x0165), which ffmpeg decodes. A superstar's music id (profile u16 114, e.g. 111 Jeff Hardy) is entry id - 100 of
music1.yaf (ids 100-201; music2.yaf holds 202-238).
"""
import struct
import sys


def entry(path, i):
    with open(path, 'rb') as f:
        h = f.read(0x30)
        assert h[:4] == b'SFAY', path
        n, tab = struct.unpack('<I', h[0x18:0x1C])[0], struct.unpack('<I', h[0x28:0x2C])[0]
        if not 0 <= i < n:
            raise SystemExit('%s has %d entries' % (path, n))
        f.seek(tab + 12 * i)
        size, off, _ = struct.unpack('<3I', f.read(12))
        f.seek(off)
        return f.read(size)


if __name__ == '__main__':
    open(sys.argv[3], 'wb').write(entry(sys.argv[1], int(sys.argv[2])))
