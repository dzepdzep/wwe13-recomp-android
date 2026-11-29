#!/usr/bin/env python3
"""xex2pe.py default.xex out.bin -> the loaded image (base address printed). Retail AES key; basic or LZX compression."""
import struct, sys, subprocess, os, hashlib
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
RETAIL = bytes([0x20,0xB1,0x85,0xA5,0x9D,0x28,0xFD,0xC3,0x40,0x58,0x3F,0xBB,0x08,0x96,0xBF,0x91])
def dec(key, data):
    d = Cipher(algorithms.AES(key), modes.CBC(b'\0'*16)).decryptor(); return d.update(data) + d.finalize()
x = open(sys.argv[1], 'rb').read()
magic, flags, hsize, _, secoff, hcount = struct.unpack('>4sIIIII', x[:24])
hdrs = {}
for i in range(hcount):
    k, v = struct.unpack('>II', x[24 + 8*i: 32 + 8*i]); hdrs[k] = v
ffi = hdrs[0x3FF]; info_size, enc, comp = struct.unpack('>IHH', x[ffi:ffi+8])
image_size, = struct.unpack('>I', x[secoff+4:secoff+8]); load, = struct.unpack('>I', x[secoff+0x110:secoff+0x114])
aes = x[secoff+0x150:secoff+0x160]
key = dec(RETAIL, aes)
body = x[hsize:]
print('enc', enc, 'comp', comp, 'image', hex(image_size), 'load', hex(load))
if comp == 1:
    blocks = [struct.unpack('>II', x[ffi+8+8*i: ffi+16+8*i]) for i in range((info_size-8)//8)]
    data = dec(key, body[:len(body)//16*16]) if enc == 1 else body
    out = bytearray(image_size); p = d = 0
    for ds, zs in blocks:
        out[d:d+ds] = data[p:p+ds]; p += ds; d += ds + zs
elif comp == 2:
    window, = struct.unpack('>I', x[ffi+8:ffi+12])
    bsize, bhash = struct.unpack('>I20s', x[ffi+12:ffi+36])
    data = dec(key, body[:len(body)//16*16]) if enc == 1 else body
    comp_out = bytearray(); p = 0
    while bsize:
        blk = data[p:p+bsize]; nsize, nhash = struct.unpack('>I20s', blk[:24]); q = 24
        while True:
            cs = (blk[q] << 8) | blk[q+1]; q += 2
            if not cs: break
            comp_out += blk[q:q+cs]; q += cs
        p += bsize; bsize, bhash = nsize, nhash
    open('/tmp/xex_lzx.bin','wb').write(comp_out)
    wbits = window.bit_length() - 1
    r = subprocess.run([os.path.dirname(os.path.abspath(__file__)) + '/lzxmain', '/tmp/xex_lzx.bin', sys.argv[2], str(image_size), str(wbits)], capture_output=True, text=True)
    print(r.stdout.strip()); out = None
else:
    out = body[:image_size]
if out is not None: open(sys.argv[2],'wb').write(out)
img = open(sys.argv[2],'rb').read(); print('MZ' if img[:2]==b'MZ' else 'BAD', len(img))
