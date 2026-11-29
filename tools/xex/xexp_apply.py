#!/usr/bin/env python3
"""xexp_apply.py default.xex default.xexp base.bin out.bin -> TU image (mirrors jsdk XexModule::ApplyPatch)."""
import struct, sys, ctypes, os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
RETAIL = bytes([0x20,0xB1,0x85,0xA5,0x9D,0x28,0xFD,0xC3,0x40,0x58,0x3F,0xBB,0x08,0x96,0xBF,0x91])
L = ctypes.CDLL(os.path.dirname(os.path.abspath(__file__)) + '/liblzx.so')
L.lzx_delta.restype = ctypes.c_size_t; S = ctypes.c_size_t; L.lzx_delta.argtypes = [ctypes.c_char_p, S, ctypes.c_char_p, S, ctypes.c_int, ctypes.c_char_p, S]
def dec(key, data):
    d = Cipher(algorithms.AES(key), modes.CBC(b'\0'*16)).decryptor(); return d.update(data) + d.finalize()
def headers(x):
    _, _, hsize, _, secoff, hcount = struct.unpack('>4sIIIII', x[:24])
    h = {}
    for i in range(hcount):
        k, v = struct.unpack('>II', x[24 + 8*i: 32 + 8*i]); h[k] = v
    return hsize, secoff, h
def delta_apply(buf, p, plen, wbits):
    end = p + plen; q = p
    while q < end:
        old, new, ul, cl = struct.unpack('>IIHH', DATA[0][q:q+12])
        sz = -4; print("rec", hex(old), hex(new), ul, cl, flush=True) if DEBUG else None
        if not (old or new or ul or cl): break
        if cl == 0: buf[new:new+ul] = bytes(ul)
        elif cl == 1: buf[new:new+ul] = bytes(buf[old:old+ul])
        else:
            sz = cl - 4
            src = bytes(DATA[0][q+12:q+12+cl]); ref = bytes(buf[old:old+ul]); out = ctypes.create_string_buffer(ul)
            got = L.lzx_delta(src, len(src), out, ul, wbits, ref, len(ref))
            if got != ul: raise SystemExit('delta fail at new=%x got %d of %d' % (new, got, ul))
            buf[new:new+ul] = out.raw
        q += 16 + sz
DATA = [None]; DEBUG = os.environ.get("DBG")
base = bytearray(open(sys.argv[1], 'rb').read()); xp = open(sys.argv[2], 'rb').read()
img = bytearray(open(sys.argv[3], 'rb').read())
bh, bsec, bhd = headers(base); ph, psec, phd = headers(xp)
pd = phd[0x5FF]; ffi = phd[0x3FF]
info_size, enc, comp = struct.unpack('>IHH', xp[ffi:ffi+8]); window, = struct.unpack('>I', xp[ffi+8:ffi+12])
wbits = window.bit_length() - 1
f = struct.unpack('>III', xp[pd:pd+12]); size_tgt, hso, hss, hto, iso, iss, ito = struct.unpack('>7I', xp[pd+0x30:pd+0x4C])
print('patch enc', enc, 'comp', comp, 'window', hex(window), 'img src/tgt', hex(iso), hex(iss), hex(ito))
# header patch on the base header
hdr = bytearray(base[:bh]); tsz = size_tgt or (hto + hss)
if tsz > len(hdr): hdr += bytes(tsz - len(hdr))
if hso: hdr[hto:hto+hss] = hdr[hso:hso+hss]
if tsz < len(hdr): hdr[tsz:] = bytes(len(hdr) - tsz)
cl, = struct.unpack('>H', xp[pd+0x4C+10:pd+0x4C+12])
DATA[0] = xp; delta_apply(hdr, pd + 0x4C, cl + 0xC, wbits)
hdr = hdr[:tsz]
_, nsec, _ = headers(bytes(hdr))
orig_key = dec(RETAIL, bytes(base[bsec+0x150:bsec+0x160]))
bkey = dec(RETAIL, bytes(hdr[nsec+0x150:nsec+0x160]))
pkey = dec(bkey, xp[psec+0x150:psec+0x160])
test = dec(bkey, xp[pd+0x20:pd+0x30]); print('image key check', test == orig_key)
new_size, = struct.unpack('>I', hdr[nsec+4:nsec+8]); print('image size', hex(len(img)), '->', hex(new_size))
if new_size > len(img): img += bytes(new_size - len(img))
body = xp[ph:]; data = dec(pkey, body[:len(body)//16*16]) if enc == 1 else body
if iso: img[ito:ito+iss] = img[iso:iso+iss]
DATA[0] = data
bsize, = struct.unpack('>I', xp[ffi+12:ffi+16]); bhash = xp[ffi+16:ffi+36]; p = 0
while bsize:
    nsize, = struct.unpack('>I', data[p:p+4])
    import hashlib; hh = hashlib.sha1(data[p:p+bsize]).digest(); print('block', p, bsize, hh == bhash, flush=True)
    bhash = data[p+4:p+24]
    delta_apply(img, p + 24, bsize - 24, wbits)
    p += bsize; bsize = nsize
open(sys.argv[4], 'wb').write(img[:new_size]); print('ok')
