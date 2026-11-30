# charport (work in progress)

Converts superstars from other WWE games' files into WWE '13 character mods (design: `docs/CHARACTER_MODS.md`). Runs once on a PC
on the owner's own files; nothing from any game is in this folder. Python 3 (run in WSL on Windows: `python3 -I <script>`).

| Script | What |
|---|---|
| `iso_extract.ps1` | Reads files out of an Xbox 360 ISO (read only). `-Set match -Match <regex> -Out <folder>`; pass the regex from a file (quoting). |
| `s09.py` | SvR 2009 (360) EPAC reader (`python3 s09.py <file.pac>` lists groups / entries / PACH parts). |
| `list_ch.py` | Lists every `chNNN.pac`'s attires (`<hex id><attire>`, e.g. `6F02` = id 111, attire 02). |
| `names09.py` | Superstar names by id from SvR 2009's `pac\ch\chEtc.pac` (CHAR/DAT records, 252 bytes). |
| `unpack09.py` | Unpacks one `chNNN.pac`: each attire's PACH parts, BPE expanded. |
| `jboy_info.py` | Header, meshes, materials, texture names (and nodes with a 2nd argument) of a WWE '13 / 2K14 JBOY. |
| `bones_svr09_to_w13.tsv` | Draft bone map SvR 2009 -> WWE '13. |
| `bpe.py` | BPE expand / store (the owner's own pac tools). |

SvR 2009 findings (2026-11-30): Jeff Hardy = id 111 (`ch111.pac`, attires 6F02 ring / 6F04 entrance), Matt Hardy = id 112
(`ch112.pac`, 7002). See `docs/CHARACTER_MODS.md` section 6.
| `renders.py` | Select pictures as PNGs to edit by hand: `export <portraits dir> <folder> [<menuHD unpack> <ref id>] [<source dds>...]` writes SSFA (512), SSFC (256), icon (64) + a WWE '13 reference and the source's; `apply <folder> <portraits dir>` takes the edited PNGs back (any size, scaled). `make_hardys.sh` applies `charport/renders/<name>_<id>/` when present. |
| `music13.py`, `yaf09.py` | Entrance music: SvR 2009 SFAY entry (music id - 100) -> PCM WEM on a free WWE '13 Music.pck carrier. |
