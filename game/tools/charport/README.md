# charport

Converts superstars from other WWE games' files into WWE '13 character mods (design: `docs/CHARACTER_MODS.md`). Runs once on a PC
on the owner's own files; nothing from any game is in this folder. Python 3 under WSL, ffmpeg (the PC's `ffmpeg.exe` works), gcc.

**One command** (`charport.py`, or `charport.ps1` from Windows with the same arguments): a mod spec (`mods/hardys.json`: source
game, WWE '13 template / record base, per superstar id, names, attires, finishers by move name) -> a mod folder (+ `--zip`):

    .\charport.ps1 mods\hardys.json -source-iso "F:\...\WWE SmackDown vs. Raw 2009 (USA, Europe).iso" `
        -wwe13 "E:\...\charport\wwe13_game" -ptools "E:\...\ptools6" -work "E:\...\charport" -zip

`-wwe13` is a WWE '13 game folder laid out like the device's `WWE 13` (it needs `pac/ch/ch<template>.pac`, `pac/ch/chEtc.pac`,
`pac/menu/menuHD.pac`, `pac/menu/mvMot.pac`, `pac/misc.pac`, `pac/mot06.pac`, `pac/m3.pac`, `pac/sound.pac`, `sound/Music.pck`, `plist360*.def/.arc`; `-tu` a title-update folder that wins over it).
The work folder caches the source files read from the disc and the WWE '13 unpacks; `<work>/renders/<name>_<id>/` holds the
select pictures as PNGs (written on the first run; edit them and run again). Output: `<work>/out/<mod>/` (or `-out`), ready
for the device's `mods/` folder. Hardys, 2026-11-30: 3 minutes from a fresh work folder, output identical to the step-by-step
build (models, titantrons, music, movesets).

The steps, each also usable on its own:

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
| `shine.py`, `hairalpha.py`, `skin.py` | For finished `chNNN.pac` files, in this order: weaker highlights on hair and clothes; the hair's transparency where WWE '13 reads it; the skin's normal shine. New conversions have all three already. |
| `movedump.py` | Collects a mod's new moves and their bases into one small zip, to find out why a move does not start. |
| `renders.py` | Select pictures as PNGs to edit by hand: `export <portraits dir> <folder> [<menuHD unpack> <ref id>] [<source dds>...]` writes SSFA (512), SSFC (256), icon (64) + a WWE '13 reference and the source's; `apply <folder> <portraits dir>` takes the edited PNGs back (any size, scaled). `charport.py` applies `<work>/renders/<name>_<id>/` when present. |
| `music13.py`, `yaf09.py` | Entrance music: SvR 2009 SFAY entry (music id - 100) -> PCM WEM on a free WWE '13 Music.pck carrier. |
| `svrmot09.py` | Reads SvR 2009 motions (`pac/m.pac` blocks): per-bone keys of the 21 animated bones + root positions. `svrmot09.py <block> [motion id]` lists them. |
| `taunt09.py` | SvR 2009 taunts -> new WWE '13 taunt moves (motion retargeted onto the WWE '13 skeleton + copies of a WWE '13 taunt's move records), nothing replaced: `taunt09.py <m.pac> <SvR body JBOY> <WWE '13 body JBOY> <WWE '13 dir> <out dir> <SvR id>:<new id or auto>:<name> ...`. Also writes the move-set editor's preview script for each new id (`pac/menu/mvMot.pac`); new taunts play in the editor (docs/CHARACTER_MODS.md section 9). |
| `moves09.py` | SvR 2009 moves WWE '13 lacks -> new WWE '13 moves (a copy of a WWE '13 move - the base - under a free id with the SvR motion, in every motion group the base is in; move database, move record, preview script, `moves.txt` for the runtime), nothing replaced: `moves09.py <m.pac> <SvR body> <WWE '13 body> <pac dirs> <out> <SvR id>:<base id>:<new id or auto>:<name> ...`. charport runs it for the moves `moveset09.py` lists as "new" (docs/CHARACTER_MODS.md section 9). |
| `commentary.py` | Commentary for the new moves: each gets its base move's rows in `pac/sound.pac` (the moves' commentary groups, and the base's named call where the base's name word is in the new name): `commentary.py <game sound.pac> <waze.bin> <moves.txt> <out sound.pac> [--named=ID,...] [--no-named=ID,...]`. charport runs it after `moves09.py` (spec: `"commentary": false`, `"commentary_named"`, `"commentary_no_named"`). |

SvR 2009 findings (2026-11-30): Jeff Hardy = id 111 (`ch111.pac`, attires 6F02 ring / 6F04 entrance), Matt Hardy = id 112
(`ch112.pac`, 7002). See `docs/CHARACTER_MODS.md` section 6.
