"""charport.py: superstars from another WWE game -> one installable WWE '13 mod, in one command.

  python3 charport.py <mod spec .json> --source-iso <SvR 2009 disc image> --wwe13 <WWE '13 game folder>
                      --ptools <the owner's ptools folder (pactool, plist)> --work <scratch folder> [--tu <title update folder>]
                      [--out <mod folder>] [--zip]

Runs under WSL / Linux (ffmpeg or the PC's ffmpeg.exe, gcc). Windows paths (E:\\...) are accepted. Everything it reads from
the games comes from the owner's own files; the mod folder it writes holds converted copies, for the owner to install.

The spec (see mods/hardys.json) names the source game, the WWE '13 superstar whose model is the template (its skeleton,
materials) and whose record the new ones copy (entrance motion, attributes), and per superstar: id, names, attires,
finisher / signature overrides by move name, select-picture name id. Steps, per superstar:
  model + attires (convert09, maskgen, build09)    select pictures + grid face (ssf09, portraits; hand-edited PNGs
  moveset (moveset09)                              from <work>/renders/<name>_<id>/ via renders.py)
  entrance music (yaf09 -> PCM, music13)           titantron (Bink 1 -> raw YUV -> k14port's kb2d_enc)
then the taunts (taunt09) and the SvR moves WWE '13 lacks (moves09; spec "move_bases" names a copied move by name),
menuHD (menu13), plist360 entries, roster.txt. The WWE '13 folder is laid out like the game's ("WWE 13" on the
device: pac/, sound/, movies/, plist360.*); a file in --tu wins over the same file there.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xiso  # noqa: E402


def unix(p):
    """E:\\x\\y -> /mnt/e/x/y under WSL; other paths unchanged."""
    m = re.match(r'^([A-Za-z]):[\\/](.*)$', p or '')
    if m and os.path.exists('/mnt/' + m.group(1).lower()):
        return '/mnt/%s/%s' % (m.group(1).lower(), m.group(2).replace('\\', '/'))
    return p


def run(*args, cwd=None, out=None):
    args = [str(a) for a in args]
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
        raise SystemExit('failed: ' + ' '.join(args[:3]))
    if out:
        open(out, 'w').write(r.stdout)
    return r.stdout


def py(script, *args, cwd='/tmp', out=None):
    return run(sys.executable, '-I', os.path.join(HERE, script), *args, cwd=cwd, out=out)


def say(msg):
    print('[charport] ' + msg, flush=True)


class Game13:
    """The WWE '13 files, the title update's first."""
    def __init__(self, folder, tu):
        self.folder, self.tu = folder, tu

    def path(self, rel):
        for base in (self.tu, self.folder):
            if base and os.path.exists(os.path.join(base, rel)):
                return os.path.join(base, rel)
        raise SystemExit('WWE \'13 file missing: ' + rel)


def ffmpeg():
    exe = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
    if not exe:
        raise SystemExit('ffmpeg not found (install it, or put the PC\'s ffmpeg.exe on the PATH)')
    win = exe.endswith('.exe')
    return exe, (lambda p: run('wslpath', '-w', os.path.abspath(p)).strip()) if win else (lambda p: p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('spec')
    ap.add_argument('--source-iso', required=True)
    ap.add_argument('--wwe13', required=True)
    ap.add_argument('--tu')
    ap.add_argument('--ptools', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out')
    ap.add_argument('--zip', action='store_true')
    a = ap.parse_args()
    spec = json.load(open(unix(a.spec)))
    if spec.get('source') != 'svr09':
        raise SystemExit('only "source": "svr09" (WWE SmackDown vs. Raw 2009, Xbox 360) so far')
    work, ptools = unix(a.work), unix(a.ptools)
    g13 = Game13(unix(a.wwe13), unix(a.tu))
    mod = unix(a.out) or os.path.join(work, 'out', spec['mod'])
    tpl, base = spec['template'], spec['record_base']
    stars = spec['superstars']
    year = spec.get('year', '')
    sv, w13, o = os.path.join(work, 'svr09'), os.path.join(work, 'w13'), os.path.join(work, 'build')
    for d in (sv, w13, o):
        os.makedirs(d, exist_ok=True)
    pactool = os.path.join(ptools, 'pactool.py')
    exe, winpath = ffmpeg()

    # ---- the source game's files (once; cached in <work>/svr09)
    want = ['pac/misc.pac', 'pac/ch/chEtc.pac', 'pac/DLC_HD.pac', 'pac/m.pac', 'sound/music1.yaf', 'sound/music2.yaf']
    for s in stars:
        want += ['pac/ch/ch%d.pac' % s['id'], 'movies/titantron/%d.bik' % s['id']]
    missing = [p for p in want if not os.path.exists(os.path.join(sv, p))]
    if missing:
        say('reading %d files from the source disc' % len(missing))
        iso = xiso.XIso(unix(a.source_iso))
        for p in missing:
            if iso.has(p):
                os.makedirs(os.path.dirname(os.path.join(sv, p)), exist_ok=True)
                iso.extract(p, os.path.join(sv, p))
            else:
                say('  (not on the disc: %s)' % p)

    # ---- the WWE '13 side (once; cached in <work>/w13)
    tdir = os.path.join(w13, 'ch%d' % tpl)
    if not os.path.exists(os.path.join(tdir, 'manifest.json')):
        say('unpacking the WWE \'13 template ch%d.pac' % tpl)
        run(sys.executable, pactool, 'unpack', g13.path('pac/ch/ch%d.pac' % tpl), tdir, cwd='/tmp')
    menu = os.path.join(w13, 'menuHD')
    if not os.path.exists(os.path.join(menu, 'manifest.json')):
        say('unpacking WWE \'13 menuHD.pac')
        run(sys.executable, pactool, 'unpack', g13.path('pac/menu/menuHD.pac'), menu, cwd='/tmp')
    waze = os.path.join(w13, 'waze.bin')
    if not os.path.exists(waze):
        sys.path.insert(0, ptools)
        from pactool import load, epk8_entries  # noqa: E402
        from bpe import bpe_expand  # noqa: E402
        import struct
        d = load(g13.path('pac/misc.pac'))
        for g, n, off, size, _, _ in epk8_entries(d):
            if (g, n) == ('MOVS', 'WAZE'):
                w = d[off:off + size]
                if w[:4] == b'BPE ':
                    _, csz, usz = struct.unpack('<III', w[4:16])
                    w = bpe_expand(w[16:16 + csz], usz, False)[0]
                open(waze, 'wb').write(w)

    # ---- per superstar
    if os.path.exists(mod):
        shutil.rmtree(mod)
    for d in ('pac/ch', 'pac/menu', 'sound', 'movies/titantron'):
        os.makedirs(os.path.join(mod, d), exist_ok=True)
    W = os.path.join(tdir, '00_EMD')
    tbody = lambda att: os.path.join(W, '000%d%s' % (tpl, att), '0000.model')  # noqa: E731
    bones = os.path.join(HERE, spec.get('bones', 'bones_svr09_to_w13.tsv'))
    kb2d = os.path.join(work, 'kb2d_enc')
    if not os.path.exists(kb2d):
        run('gcc', '-O2', '-I.', 'kb2d_enc.c', '-o', kb2d, '-lm', cwd=os.path.join(HERE, '..', 'k14port'))
    songs, lines, sbodies, news = [], [], {}, {}
    for s in stars:
        cid, key = s['id'], s.get('key', s['short'].lower())
        say('%s (%d)' % (s['name'], cid))
        un = os.path.join(sv, 'un', 'ch%d' % cid)
        if not os.path.exists(un):
            py('unpack09.py', os.path.join(sv, 'pac/ch/ch%d.pac' % cid), un)
        attires = s.get('attires') or {}
        if not attires:
            have = sorted(os.listdir(un))
            attires = {'02': have[0], '04': have[1] if len(have) > 1 else have[0]}
        ring = os.path.join(un, attires['02'])
        sbodies[cid] = os.path.join(ring, '0.JBOY')
        # model: body per attire, hair and extra piece (in the body's frame)
        bodies = {}
        for att, src in sorted(attires.items()):
            bodies[att] = os.path.join(o, '%s_body%s.model' % (key, att))
            info = py('convert09.py', os.path.join(un, src, '0.JBOY'), tbody(att if os.path.exists(tbody(att)) else '02'),
                      bones, bodies[att])
            if att == '02':
                H = re.search(r'y shift ([-0-9.]+)', info).group(1)
        hair = os.path.join(o, key + '_hair.model')
        py('convert09.py', os.path.join(ring, '2710.JBOY'), tbody('02'), bones, hair,
           '--piece', os.path.join(W, '000%d02' % tpl, '10000.model'), '--shift', H)
        mask = os.path.join(o, key + '_mask.dds')
        py('maskgen.py', mask, bodies['02'], hair)
        wk = os.path.join(o, 'work%d' % cid)
        py('build09.py', tdir, cid, wk, *['%s=%s,%s,hair=%s,mask=%s' % (att, os.path.join(un, src), bodies[att], hair, mask)
                                         for att, src in sorted(attires.items())])
        run(sys.executable, pactool, 'pack', wk, os.path.join(mod, 'pac/ch/ch%d.pac' % cid), cwd='/tmp')
        # select pictures and grid face (+ hand-edited PNGs)
        ssf = os.path.join(sv, 'ssf')
        py('ssf09.py', os.path.join(sv, 'pac/DLC_HD.pac'), cid, ssf)
        pdir = os.path.join(o, 'portraits%d' % cid)
        py('portraits.py', os.path.join(ssf, 'SSFA_%d.dds' % cid), os.path.join(ssf, 'SSFC_%d.dds' % cid), pdir,
           *([s['face_box']] if s.get('face_box') else []))
        rdir = os.path.join(work, 'renders', '%s_%d' % (key, cid))
        if os.path.isdir(rdir):
            py('renders.py', 'apply', rdir, pdir)
        else:
            py('renders.py', 'export', pdir, rdir, menu, base, os.path.join(ssf, 'SSFA_%d.dds' % cid),
               os.path.join(ssf, 'SSFC_%d.dds' % cid))
        # moveset
        rep = os.path.join(o, 'moves%d.txt' % cid)
        bases = ';'.join('%s=%s' % kv for kv in sorted(spec.get('move_bases', {}).items()))
        mout = py('moveset09.py', os.path.join(sv, 'pac/misc.pac'), os.path.join(sv, 'pac/ch/chEtc.pac'), waze,
                  g13.path('pac/ch/chEtc.pac'), ptools, cid, rep, '--set=' + s.get('finishers', ''),
                  '--bases=' + bases).strip().split('\n')
        moves = mout[-1]
        news[cid] = [ln.split(' ', 3)[1:] for ln in mout if ln.startswith('new ')]  # [SvR id, field:base,..., name]
        say('  moveset: ' + open(rep).readline().split('moves: ')[-1].strip() + '; %d WWE \'13 lacks, %d placed as they are'
            % (len(news[cid]), sum(1 for ln in mout if ln.startswith('put '))))
        # entrance music, titantron
        song = None
        mid = s.get('music_id', cid)
        yaf, entry = ('music1.yaf', mid - 100) if mid < 202 else ('music2.yaf', mid - 202)
        if s.get('music', True) and os.path.exists(os.path.join(sv, 'sound', yaf)):
            raw = os.path.join(o, 'song%d.xma.wav' % cid)
            py('yaf09.py', os.path.join(sv, 'sound', yaf), entry, raw)
            song = 'svr09_music_%d.wav' % cid
            run(exe, '-hide_banner', '-loglevel', 'error', '-y', '-i', winpath(raw), '-ac', '2', '-ar', '48000', '-c:a',
                'pcm_s16le', winpath(os.path.join(o, song)))
            songs.append(song)
        tron = ''
        bik = os.path.join(sv, 'movies/titantron/%d.bik' % s.get('titantron_id', cid))
        if s.get('titantron', True) and os.path.exists(bik):
            yuv = os.path.join(o, 'tron%d.yuv' % cid)
            run(exe, '-hide_banner', '-loglevel', 'error', '-y', '-i', winpath(bik), '-vf', 'scale=320:320', '-pix_fmt',
                'yuv420p', '-f', 'rawvideo', winpath(yuv))
            tron = str(s.get('wwe13_titantron', cid))
            run(kb2d, '--yuv', 320, 320, yuv, os.path.join(mod, 'movies/titantron/%s.bik2' % tron))
            os.remove(yuv)
        name = s['name'] + (" '" + year if year else '')
        short = s['short'] + (" '" + year if year else '')
        # brand (record 0x1c-0x1f, 4 bytes alike): 0 Raw, 1 SmackDown, 4 Legend, 5 Attitude Era; without it the copied
        # superstar's (Christian's SmackDown)
        brands = {'raw': 0, 'smackdown': 1, 'legend': 4, 'attitude era': 5}
        brand = s.get('brand', spec.get('brand'))
        rec = [r for r in (spec.get('body_size', ''),) if r]
        if brand is not None:
            rec += ['%x:%x' % (0x1c + k, brands[brand.lower()]) for k in range(4)]
        lines.append([cid, base, name, short, s.get('dsbd', ''), tron, song, s.get('entrance', ''), moves, ','.join(rec)])

    # ---- taunts: each superstar's own SvR taunts (profile fields 5-8) as new WWE '13 moves, in his taunt fields 0xb-0xe;
    # nothing of the game's is replaced (taunt09.py: free ids from 37420, copies of Christian 1's records, and the
    # move-set editor's preview script in pac/menu/mvMot.pac). "taunts": false in the spec leaves them out.
    shared = []
    if spec.get('taunts', True) and os.path.exists(os.path.join(sv, 'pac/m.pac')):
        say('taunts')
        import struct
        import moveset09 as M
        from s09 import epac
        pro = M.svr_chetc(os.path.join(sv, 'pac/ch/chEtc.pac'), 'PRO')
        d = open(os.path.join(sv, 'pac/misc.pac'), 'rb').read()
        sname = M.table(next(d[o:o + n] for g, e, o, n in epac(d) if e.strip() == 'WAZE'), 160, 144, 120)
        fields, order = {}, []
        for s in stars:
            fields[s['id']] = list(struct.unpack('<248H', pro[s['id']][:496])[5:9])
            for t in fields[s['id']]:
                if t in sname and t not in order:
                    order.append(t)

        def tname(n):  # "Matt Hardy 1" -> "Matt Hardy '09 1"
            m = re.match(r'^(.*?)(\s+\d+)?$', n.strip())
            return m.group(1) + (" '" + year if year else '') + (m.group(2) or '')
        game = ','.join(g13.path('pac/%s.pac' % f) for f in ('mot06', 'm3', 'misc', 'menu/mvMot'))
        out = py('taunt09.py', os.path.join(sv, 'pac/m.pac'), sbodies[stars[0]['id']], tbody('02'), game, mod,
                 *['%d:auto:%s' % (t, tname(sname[t])) for t in order])
        new = {int(a): int(b) for _, a, b in (ln.split() for ln in out.split('\n') if ln.startswith('taunt '))}
        for i, s in enumerate(stars):
            pat = ','.join('%x:%x' % (0x16 + 2 * k, new[t]) for k, t in enumerate(fields[s['id']]) if t in new)
            lines[i][8] = ','.join(x for x in (lines[i][8], pat) if x)
            say('  %s: %s' % (s['short'], ', '.join('%s (%d)' % (tname(sname[t]), new[t])
                                                   for t in fields[s['id']] if t in new)))
        shared = ['pac/mot06.pac', 'pac/m3.pac', 'pac/misc.pac'] +             (['pac/menu/mvMot.pac'] if os.path.exists(os.path.join(mod, 'pac/menu/mvMot.pac')) else [])

    # ---- moves: each superstar's own SvR moves WWE '13 lacks (moveset09's "new" lines) as new WWE '13 moves in the fields
    # moveset09 chose; nothing of the game's is replaced (moves09.py: a copy of a WWE '13 move - the base - under a free
    # id with SvR's motion, in every motion group the base is in, on top of the taunts' pacs; moves.txt for the runtime,
    # game/src/mod_moves.cpp). "moves": false in the spec leaves them out; "move_bases" names a base by move name.
    todo, where = [], {}  # (SvR id, candidates) -> [(superstar, {base: field})]
    for s in stars:
        for sid, cands, name in news.get(s['id'], []):
            fb = [c.split(':') for c in cands.split(',')]
            key = (int(sid), tuple(int(b) for _, b in fb))
            if key not in where:
                todo.append((key, name))
                where[key] = []
            where[key].append((s['id'], {int(b): f for f, b in fb}))
    if todo and spec.get('moves', True) and os.path.exists(os.path.join(sv, 'pac/m.pac')):
        say('moves (%d)' % len(todo))
        dirs = [os.path.join(mod, 'pac')] + [os.path.join(b, 'pac') for b in (g13.tu, g13.folder) if b]
        out = py('moves09.py', os.path.join(sv, 'pac/m.pac'), sbodies[stars[0]['id']], tbody('02'), ','.join(dirs), mod,
                 *['%d:%s:auto:%s' % (sid, '/'.join(map(str, bs)), name) for (sid, bs), name in todo]).split('\n')
        res = [ln.split(' - ', 1)[-1] if ln.startswith('skip ') else ln.split() for ln in out
               if ln.startswith(('move ', 'skip '))]  # one per move, in order
        idx = {s['id']: i for i, s in enumerate(stars)}
        filled = {s['id']: set() for s in stars}
        for (key, name), r in zip(todo, res):
            if isinstance(r, str):
                why = r.split('; ')
                say('  %s: left out (%s%s)' % (name, why[0], '; %d more copies tried' % (len(why) - 1) if len(why) > 1 else ''))
                continue
            nid, b = int(r[2]), int(r[3])
            put = []
            for cid, fields in where[key]:
                off = fields[b]
                if off in filled[cid]:  # (a field another new move took)
                    say('  %s: %s field %s taken' % (name, stars[idx[cid]]['short'], off))
                    continue
                filled[cid].add(off)
                i = idx[cid]
                pats = [p for p in lines[i][8].split(',') if p and p.split(':')[0] != off]
                lines[i][8] = ','.join(pats + ['%s:%x' % (off, nid)])
                put.append('%s field %s' % (stars[idx[cid]]['short'], off))
            say('  %s (%d, a copy of %d): %s' % (name, nid, b, ', '.join(put)))
        for ln in out:
            if ln.startswith('wrote '):
                rel = os.path.relpath(ln[6:].strip(), mod).replace(os.sep, '/')
                if rel.startswith('pac/') and rel not in shared:
                    shared.append(rel)
        # commentary: each new move gets its base's calls in pac/sound.pac (commentary.py; the base's name said out loud only
        # where it fits the new name). "commentary": false in the spec leaves sound.pac alone; "commentary_named" /
        # "commentary_no_named" list new move ids to force the named call on or off.
        mtxt = os.path.join(mod, 'moves.txt')
        if spec.get('commentary', True) and os.path.exists(mtxt):
            say('commentary')
            extra = ['--named=' + ','.join(map(str, spec.get('commentary_named', [])))] if spec.get('commentary_named') else []
            extra += ['--no-named=' + ','.join(map(str, spec.get('commentary_no_named', [])))] if spec.get('commentary_no_named') else []
            for ln in py('commentary.py', g13.path('pac/sound.pac'), waze, mtxt, os.path.join(mod, 'pac/sound.pac'), *extra).split('\n'):
                if ln.startswith('commentary '):
                    say('  ' + ln[len('commentary '):])
            if 'pac/sound.pac' not in shared:
                shared.append('pac/sound.pac')

    # ---- matches: both records of a new move / taunt the same motion, small enough for a match's buffers, the two wrestlers'
    # equally long, taunts in the groups a match reads too (matchfix.py; writes the changed pacs into the mod)
    if any(f.startswith('pac/mot') for f in shared):
        say('motions for matches')
        dirs = [os.path.join(b, 'pac') for b in (g13.tu, g13.folder) if b]
        for ln in py('matchfix.py', mod, mod, '--base', ','.join(dirs)).split('\n'):
            if ln.startswith('wrote pac/') and ln[6:].strip() not in shared:
                shared.append(ln[6:].strip())

    # ---- shared files: menuHD, plist360, music package, roster
    say('select screen pictures (menuHD)')
    mw = os.path.join(o, 'menu_work')
    py('menu13.py', ptools, menu, mw, *['%d=%s' % (s['id'], os.path.join(o, 'portraits%d' % s['id'])) for s in stars])
    run(sys.executable, pactool, 'pack', mw, os.path.join(mod, 'pac/menu/menuHD.pac'), cwd='/tmp')
    say('file list (plist360)')
    sys.path.insert(0, ptools)
    import plist  # noqa: E402
    for sfx in ('', '_4x3'):
        d, arc = os.path.join(mod, 'plist360%s.def' % sfx), os.path.join(mod, 'plist360%s.arc' % sfx)
        shutil.copy(g13.path('plist360%s.def' % sfx), d)
        shutil.copy(g13.path('plist360%s.arc' % sfx), arc)
        for s in stars:
            plist.add(d, arc, 'pac\\ch\\ch%d.pac' % s['id'], os.path.join(mod, 'pac/ch/ch%d.pac' % s['id']), d, arc)
        if sfx == '':
            plist.replace(d, arc, 'pac\\menu\\menuHD.pac', os.path.join(mod, 'pac/menu/menuHD.pac'), arc)
        for f in shared:  # (the taunts' motion / move database / move record pacs)
            plist.replace(d, arc, f.replace('/', '\\'), os.path.join(mod, f), arc)
    nums = {}
    if songs:
        say('entrance music (Music.pck)')
        for ln in py('music13.py', g13.path('sound/Music.pck'), os.path.join(mod, 'sound/Music.pck'), *songs, cwd=o).split('\n'):
            if ln.strip():
                f, n = ln.split()
                nums[f] = n
    # values an earlier build of the mod put in a field ("was" in the spec): a save that still has one gets the new value
    # (roster_mods.cpp; "~off:value" at the end of the moveset, where a build before that stops reading)
    for i, s in enumerate(stars):
        was = [w for w in s.get('was', '').split(',') if ':' in w]
        if was:
            lines[i][8] = ','.join([lines[i][8]] + ['~' + w.strip().lower() for w in was])
    with open(os.path.join(mod, 'roster.txt'), 'w') as f:
        f.write('# %s: converted by game/tools/charport/charport.py from %s. Record base %d, model template %d.\n'
                '# id|copy|name|short|DSBD(hex)|titantron|music|entrance|moveset|record bytes\n' % (
                    spec['mod'], spec.get('source_name', spec['source']), base, tpl))
        for ln in lines:
            ln[6] = nums.get(ln[6], '') if ln[6] else ''
            f.write('|'.join(str(x) for x in ln) + '\n')
    if a.zip:
        shutil.make_archive(mod, 'zip', os.path.dirname(mod), os.path.basename(mod))
        say('zip: ' + mod + '.zip')
    say('done: ' + mod)


if __name__ == '__main__':
    main()
