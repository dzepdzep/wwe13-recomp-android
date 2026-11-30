"""renders.py: the select-screen pictures of a converted superstar as PNGs to edit by hand, and back.

  renders.py export <portraits dir> <folder> [<WWE '13 menuHD unpack dir> <reference id>] [<source picture> ...]
  renders.py apply <folder> <portraits dir>

export writes, for portraits.py's output (SSFA/SSFB/SSFC/icon .dds):
  SSFA.png   512x512  the big render on the select screen (VS screen, superstar info); SSFB is the same picture
  SSFC.png   256x256  the smaller full-body render
  icon.png    64x64   the face in the select grid (opaque)
plus ref_*.png (a WWE '13 superstar's own pictures, for the look) and src_*.png (the source game's pictures), and a README.
apply reads back every SSFA / SSFB / SSFC / icon .png in the folder (any size: it is scaled to WWE '13's, keeping the aspect
ratio, transparent margins) and rewrites the matching .dds; SSFA.png also replaces SSFB unless an SSFB.png is there.

PNG in and out goes through ffmpeg (the PC's: ffmpeg or ffmpeg.exe under WSL).
"""
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portraits  # noqa: E402

SIZES = {'SSFA': 512, 'SSFB': 512, 'SSFC': 256, 'icon': 64}


def _ffmpeg():
    exe = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
    if not exe:
        raise SystemExit('ffmpeg not found')
    win = exe.endswith('.exe') and os.path.exists('/proc/version')

    def path(p):
        return subprocess.run(['wslpath', '-w', os.path.abspath(p)], capture_output=True, text=True).stdout.strip() if win else p
    return exe, path


def to_png(px, w, h, png):
    exe, path = _ffmpeg()
    raw = bytes(v for row in px for p in row for v in p)
    subprocess.run([exe, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '%dx%d' % (w, h),
                    '-i', '-', path(png)], input=raw, check=True)


def from_png(png, size):
    """The picture scaled to fit size x size (aspect kept, centred, transparent margins), as rows of RGBA tuples."""
    exe, path = _ffmpeg()
    vf = ('scale=%d:%d:force_original_aspect_ratio=decrease:flags=lanczos,format=rgba,'
          'pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=0x00000000' % (size, size, size, size))
    raw = subprocess.run([exe, '-hide_banner', '-loglevel', 'error', '-i', path(png), '-vf', vf, '-f', 'rawvideo',
                          '-pix_fmt', 'rgba', '-'], capture_output=True, check=True).stdout
    assert len(raw) == size * size * 4, png
    return [[tuple(raw[4 * (y * size + x):4 * (y * size + x) + 4]) for x in range(size)] for y in range(size)]


def export(pdir, folder, menu=None, ref=None, sources=()):
    os.makedirs(folder, exist_ok=True)
    for name in ('SSFA', 'SSFC', 'icon'):
        px, w, h = portraits.read_dds(os.path.join(pdir, name + '.dds'))
        to_png(px, w, h, os.path.join(folder, name + '.png'))
    if menu and ref:
        from s09 import unbpe
        for name, sub in (('SSFA', '01_SSFA'), ('SSFC', '03_SSFC')):
            p = os.path.join(menu, sub, '%04d' % int(ref), 'raw.bpe')
            if os.path.exists(p):
                tmp = os.path.join(folder, '.ref.dds')
                open(tmp, 'wb').write(unbpe(open(p, 'rb').read()))
                px, w, h = portraits.read_dds(tmp)
                os.remove(tmp)
                to_png(px, w, h, os.path.join(folder, 'ref_%s.png' % name))
    for s in sources:
        px, w, h = portraits.read_dds(s)
        to_png(px, w, h, os.path.join(folder, 'src_' + os.path.splitext(os.path.basename(s))[0] + '.png'))
    open(os.path.join(folder, 'README.txt'), 'w').write(
        "Edit SSFA.png (big render, 512x512), SSFC.png (small full-body render, 256x256) and icon.png (grid face, 64x64).\n"
        "Keep a transparent background on SSFA / SSFC; icon.png is opaque. Bigger pictures are fine: they are scaled down.\n"
        "ref_*.png: a WWE '13 superstar's own pictures, for the framing. src_*.png: the source game's pictures.\n"
        "Then rebuild the mod (make_hardys.sh picks this folder up).\n")


def apply(folder, pdir):
    done = []
    for name, size in SIZES.items():
        png = os.path.join(folder, name + '.png')
        if not os.path.exists(png):
            if name == 'SSFB' and os.path.exists(os.path.join(folder, 'SSFA.png')):
                png = os.path.join(folder, 'SSFA.png')
            else:
                continue
        px = from_png(png, size)
        if name == 'icon':  # grid faces are opaque: over the select screen's dark grey
            px = [[tuple(int(p[t] * p[3] / 255 + (52, 54, 70)[t] * (1 - p[3] / 255) + .5) for t in range(3)) + (255,)
                   for p in row] for row in px]
        portraits.write_dds(os.path.join(pdir, name + '.dds'), px, size, size)
        done.append(name)
    print('applied', done)


if __name__ == '__main__':
    if sys.argv[1] == 'export':
        a = sys.argv[2:]
        menu, ref = (a[2], a[3]) if len(a) >= 4 else (None, None)
        export(a[0], a[1], menu, ref, a[4:])
    elif sys.argv[1] == 'apply':
        apply(sys.argv[2], sys.argv[3])
