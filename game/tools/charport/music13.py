"""music13.py <WWE '13 Music.pck> <out Music.pck> <song.wav> [<song.wav> ...]

Puts songs into WWE '13's entrance music package (Wwise AKPK, big-endian) the way game/tools/k14port does for 2K14 music:
an unused music number (519-578: Play_MUS_<n>_0_0 events whose sound is a prefetch+stream carrier) gets each song.
WWE '13's own music is Wwise Vorbis, which has no free encoder; Wwise plays PCM in every build, so each song becomes
a 16-bit big-endian PCM WEM (RIFX, like the console's own files) and its carrier sound's source type becomes PCM.
Prints "<song file> <music number>" per song (roster.txt field 7).

The songs are any WAV files ffmpeg wrote (16-bit little-endian PCM): `ffmpeg -i <source> -ac 2 -ar 48000 -c:a pcm_s16le x.wav`.
"""
import os
import shutil
import struct
import sys

EV, MU = 0xF4757CCF, 0x9A4847CB  # the entrance music event bank and media bank
PCM_PLUGIN = 0x00010001          # AKCODECID_PCM (Vorbis is 0x00040001)


def be32(b, o):
    return struct.unpack('>I', b[o:o + 4])[0]


def fnv(s):
    h = 2166136261
    for c in s.lower().encode():
        h = (h * 16777619) & 0xFFFFFFFF
        h ^= c
    return h


def chunks(d):
    out, p = {}, 0
    while p + 8 <= len(d):
        n = be32(d, p + 4)
        out[d[p:p + 4]] = (p + 8, n)
        p += 8 + n
    return out


def hirc(d):
    c = chunks(d)
    objs = {}
    if b'HIRC' not in c:
        return objs
    q = c[b'HIRC'][0]
    n = be32(d, q)
    q += 4
    for _ in range(n):
        ln = be32(d, q + 1)
        objs[be32(d, q + 5)] = (d[q], q, ln)  # (type, position of the type byte, body length)
        q += 5 + ln
    return objs


def read_pck(f):
    h = f.read(8)
    h += f.read(be32(h, 4))
    assert h[:4] == b'AKPK'
    ver, ls, bs, ss, es = struct.unpack('>5I', h[8:28])

    def ents(q):
        n = be32(h, q)
        return [list(struct.unpack('>5I', h[q + 4 + 20 * i:q + 24 + 20 * i])) for i in range(n)]
    return h, ver, ls, bs, ss, es, ents(28 + ls), ents(28 + ls + bs)


def pcm_wem(wav):
    """A RIFF / 16-bit PCM WAV -> RIFX PCM WEM (Wwise's 24-byte extensible 'fmt ', big-endian samples)."""
    d = open(wav, 'rb').read()
    assert d[:4] == b'RIFF' and d[8:12] == b'WAVE', wav
    p, fmt, data = 12, None, None
    while p + 8 <= len(d):
        tag, n = d[p:p + 4], struct.unpack('<I', d[p + 4:p + 8])[0]
        if tag == b'fmt ':
            fmt = struct.unpack('<HHIIHH', d[p + 8:p + 24])
        elif tag == b'data':
            data = d[p + 8:p + 8 + n]
        p += 8 + n + (n & 1)
    tag, ch, rate, _, _, bits = fmt
    assert tag == 1 and bits == 16, 'expected 16-bit PCM: ' + wav
    n = len(data) // 2
    samples = struct.unpack('<%dh' % n, data[:2 * n])
    body = struct.pack('>%dh' % n, *samples)
    f = struct.pack('>HHIIHHHHI', 0xFFFE, ch, rate, rate * ch * 2, ch * 2, 16, 6, 16, (1 << ch) - 1)
    out = b'WAVE' + b'fmt ' + struct.pack('>I', len(f)) + f + b'data' + struct.pack('>I', len(body)) + body
    return b'RIFX' + struct.pack('>I', len(out)) + out


def main(src, dst, songs):
    f = open(src, 'rb')
    h, ver, ls, bs, ss, es, banks, streams = read_pck(f)

    def read_at(off, n):
        f.seek(off)
        return f.read(n)
    ev = mu = None
    for e in banks:
        if e[0] == EV:
            ev = read_at(e[3] * e[1], e[2])
        if e[0] == MU:
            mu, mu_ent = read_at(e[3] * e[1], e[2]), e
    E, M = hirc(ev), hirc(mu)

    def sound_of(n):  # event Play_MUS_<n>_0_0 -> its play action -> the music container -> its sound
        it = E.get(fnv('Play_MUS_%04d_0_0' % n))
        if not it or it[2] < 12:
            return 0
        a = E.get(be32(ev, it[1] + 5 + 8))
        if not a or a[2] < 10:
            return 0
        r = M.get(be32(ev, a[1] + 5 + 6))
        if not r:
            return 0
        for o in range(r[2] - 3):
            s = M.get(be32(mu, r[1] + 5 + o))
            if s and s[0] == 2:
                return be32(mu, r[1] + 5 + o)
        return 0

    def carrier(n):
        s = sound_of(n)
        return s if s and be32(mu, M[s][1] + 5 + 8) == 2 else 0
    taken = {e[0] for e in streams}
    free, used = [], set()
    for n in range(519, 579):
        s = carrier(n)
        if s and s not in used:
            free.append((n, s))
            used.add(s)
    if len(free) < len(songs):
        raise SystemExit('only %d free music numbers' % len(free))
    change, out_num, media = {}, {}, []
    for song, (n, s) in zip(songs, free):
        mid = fnv('charport ' + os.path.basename(song))
        while mid in taken:
            mid = (mid + 1) & 0xFFFFFFFF
        taken.add(mid)
        change[s] = mid
        out_num[song] = n
        media.append((mid, pcm_wem(song)))
    # the media bank: the carriers stream the new media from the start (their prefetch parts dropped), source type PCM
    order = sorted((o[1], oid) for oid, o in M.items())
    objs, drop = [], set()
    for pos, oid in order:
        t, _, ln = M[oid]
        b = mu[pos + 5:pos + 5 + ln]
        if oid in change:
            drop.add(be32(b, 12))
            b = b[:4] + struct.pack('>IIII', PCM_PLUGIN, 1, change[oid], change[oid]) + b[28:]
        objs.append((t, b))
    c = chunks(mu)
    s0, ln0 = c[b'DIDX']
    ds0 = c[b'DATA'][0]
    didx, data = b'', bytearray()
    for i in range(ln0 // 12):
        mid, off, size = struct.unpack('>3I', mu[s0 + 12 * i:s0 + 12 * i + 12])
        if mid in drop:
            continue
        data += bytes(-len(data) % 16)
        didx += struct.pack('>3I', mid, len(data), size)
        data += mu[ds0 + off:ds0 + off + size]
    newmu, p = b'', 0
    while p + 8 <= len(mu):
        tag, ln = mu[p:p + 4], be32(mu, p + 4)
        body = mu[p + 8:p + 8 + ln]
        if tag == b'HIRC':
            body = struct.pack('>I', len(objs)) + b''.join(bytes([t]) + struct.pack('>I', len(b)) + b for t, b in objs)
        elif tag == b'DIDX':
            body = didx
        elif tag == b'DATA':
            body = bytes(data)
        newmu += tag + struct.pack('>I', len(body)) + body
        p += 8 + ln
    room = -(-mu_ent[2] // mu_ent[1]) * mu_ent[1]
    if len(newmu) > room:
        raise SystemExit('music bank grew past its room')
    f.close()
    shutil.copyfile(src, dst)
    o = open(dst, 'r+b')
    o.seek(mu_ent[3] * mu_ent[1])
    o.write(newmu + bytes(room - len(newmu)))
    mu_ent[2] = len(newmu)
    o.seek(0, 2)
    end, blk = o.tell(), 2048
    for mid, wem in media:
        pos = -(-end // blk)
        o.seek(pos * blk)
        o.write(wem)
        end = pos * blk + len(wem)
        streams.append([mid, blk, len(wem), pos, 0])
    streams.sort(key=lambda e: e[0])
    banks.sort(key=lambda e: e[0])
    bl = struct.pack('>I', len(banks)) + b''.join(struct.pack('>5I', *e) for e in banks)
    sl = struct.pack('>I', len(streams)) + b''.join(struct.pack('>5I', *e) for e in streams)
    new_ids = {m for m, _ in media}
    first = min(e[3] * e[1] for e in banks + streams if e[0] not in new_ids)
    ext = h[28 + ls + bs + ss:28 + ls + bs + ss + es]
    head = b'AKPK' + struct.pack('>I', 20 + ls + len(bl) + len(sl) + es)
    head += struct.pack('>5I', ver, ls, len(bl), len(sl), es) + h[28:28 + ls] + bl + sl + ext
    if len(head) > first:
        raise SystemExit('music package header too big')
    o.seek(0)
    o.write(head + bytes(first - len(head)))
    o.close()
    for song in songs:
        print(song, out_num[song])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
