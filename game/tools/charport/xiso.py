"""xiso.py: reads files out of an Xbox 360 disc image (XDVDFS; plain XISO, XGD2, XGD3). Read only.

  python3 xiso.py <image.iso> list
  python3 xiso.py <image.iso> get <path inside, e.g. pac/ch/ch111.pac> <out file>
(The same walk as iso_extract.ps1, for the tools that run under WSL / Linux.)
"""
import struct
import sys

MAGIC = b'MICROSOFT*XBOX*MEDIA'


class XIso:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.base = None
        for cand in (0, 0x18300000, 0xFD90000, 0x2080000):
            self.f.seek(cand + 0x10000)
            if self.f.read(20) == MAGIC:
                self.base = cand
                break
        if self.base is None:
            raise SystemExit('%s: not an Xbox 360 disc image' % path)
        self.f.seek(self.base + 0x10000)
        vd = self.f.read(28)
        self.files = {}
        self._walk(*struct.unpack('<II', vd[20:28]), '')

    def _read(self, off, n):
        self.f.seek(off)
        return self.f.read(n)

    def _walk(self, sector, size, prefix):
        if size <= 0:
            return
        data = self._read(self.base + sector * 2048, size)
        stack, seen = [0], set()
        while stack:
            o = stack.pop()
            if o + 14 > len(data) or o in seen:
                continue
            seen.add(o)
            left, right, start, ln = struct.unpack('<HHII', data[o:o + 12])
            if left == 0xFFFF and right == 0xFFFF:
                continue
            attr, nlen = data[o + 12], data[o + 13]
            name = data[o + 14:o + 14 + nlen].decode('latin1')
            path = prefix + '/' + name if prefix else name
            if attr & 0x10:
                self._walk(start, ln, path)
            else:
                self.files[path.lower()] = (path, start, ln)
            if left:
                stack.append(left * 4)
            if right:
                stack.append(right * 4)

    def has(self, path):
        return path.replace('\\', '/').lower() in self.files

    def get(self, path):
        _, start, ln = self.files[path.replace('\\', '/').lower()]
        return self._read(self.base + start * 2048, ln)

    def extract(self, path, out):
        with open(out, 'wb') as o:
            o.write(self.get(path))


if __name__ == '__main__':
    x = XIso(sys.argv[1])
    if sys.argv[2] == 'list':
        for p, s, n in sorted(x.files.values()):
            print('%12d  %s' % (n, p))
    else:
        x.extract(sys.argv[3], sys.argv[4])
