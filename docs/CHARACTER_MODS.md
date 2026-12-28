# Character mods: importing wrestlers from other WWE games (feasibility and design)

Status 2026-11-30: investigation only (no other game is recompiled or run for this). Nothing here is built yet beyond what section 1 lists.
Priority: the base WWE '13 Android port comes first; this document fixes the architecture so character mods slot in later.

## 0. Rules this design keeps

- WWE '13 is the only game and engine that runs. No other WWE game is recompiled, emulated or loaded at runtime.
- Other games are used only as **asset sources**, once, on a PC (or the device), from the owner's / player's own legally obtained
  local files. The output is plain WWE '13-format files; a finished mod never needs the source game, its executable, ISO or install.
- Where a source feature cannot exist in WWE '13 (an animation, an entrance, a mechanic), the mod uses a WWE '13 equivalent.
- Converted mods contain the source game's art: they never go in this repo or the APK (HANDOFF section 0). How the owner shares
  them is the owner's decision.

## 1. What already exists (shipped since v1.0.0)

| Piece | Where | What it does |
|---|---|---|
| Mod overlays | `sdk/src/system/runtime.cpp`, `sdk/src/ui/windowed_app_main_sdl.cpp` (`REX_MOD_OVERLAYS`, `mods/enabled.txt`) | Mod folders laid over the game's files in load order; a mod is just WWE '13 files at their game paths. |
| Launcher mod manager | `android/apk/java/com/toni/wwe13/LauncherActivity.java` (`installMod`, "Add mod (.zip)…") | Installs a .zip as a mod folder, enables / orders mods. |
| Extra roster slots | `game/src/roster_mods.cpp` | A mod's `roster.txt` adds superstar ids 100-499 that WWE '13 does not use; the record is copied in memory from an existing wrestler and overridden field by field (name, short name, select picture id, titantron, music, entrance, moveset u16 fields, attribute bytes). No existing wrestler is replaced: extra **select-screen pages** (R3) hold the mod superstars, 43 per page. |
| 2K14 importer | `game/tools/k14port/` (launcher: "Port from my WWE 2K14 disc") | Converts the 38 2K14 superstars WWE '13 lacks into one mod folder from the player's disc: models + attires, select pictures, names, titantrons (Bink 2 KB2f -> KB2d), entrance music (Wwise), entrances (EVP/EVZ), movesets (field map learned from the wrestlers both games share) and ratings. |
| PC pac tools | owner's `wwe13_tl/ptools6` (not in the repo): `pactool.py`, `bpe.py`, `unxctd.py`, `plist.py`, `port_*.py` | Unpack / repack WWE '13 .pac (XCTD LZX -> EPK8 -> PACH -> BPE), DLC lists, the Python originals of k14port's steps. |

So "roster integration", "extra slots without replacing anyone", "installable packages" and a working converter for one source game
already exist. What is missing is converters for source games of **other generations**, and a package format that lets several
independent character mods coexist safely (section 4).

## 2. The file formats, by source game (checked on the owner's files, 2026-11-30)

| Game (platform) | Character file | Container | Model | Textures | Distance from WWE '13 |
|---|---|---|---|---|---|
| WWE '13 (360) | `pac/ch/chNNN.pac`, one EPK8 entry per attire (`000NNNaa`) | XCTD (0x0FF512ED, LZX) -> EPK8 -> PACH -> BPE | `JBOY` (big-endian YOBJ), part 0 of the attire PACH (~650 KB) | XPR2 (360 tiled), parts 10-15 | - |
| WWE 2K14 (360) | same | same | same | same | Same generation: models copy over unchanged (k14port, proven). |
| SvR 2007 (360) | `pac/ch/chNN.pac` (2-digit ids) | `EPAC` (older layout; pactool's EPK8/EPAC reader does not parse it) -> PACH -> BPE | `JBOY`, older revision | `DDS ` (100 in one file) | Older YOBJ + older skeleton and animation system; needs a real model converter. |
| SvR 2011 (360) | in the ISO (`D:Gameswwe decomp`) | probably EPAC/EPK8-era | `JBOY` | XPR2 / DDS | Last game before WWE '12's animation overhaul; needs a model converter + rig. |
| WWE 2K16 (PC) | `pac/ch/` (428 files) | `EPK8` (the same container as WWE '13 once decompressed) | PC YOBJ (little-endian, x64 era) | DDS (DX11) | New-gen: different skeleton, much heavier meshes; the container is the familiar one. |
| WWE 2K17 / 2K18 / 2K19 (PC) | `pac/ch/chNNNNN.pac` (5-digit ids: id + attire; 371 / 848 / 1018 files) | `HSPC`: one high-entropy payload from 0x800 (not zlib), small ZLIB blocks at the end (a plugin-version string, a 7 KB table). 2K19 ships `oo2core_6_win64.dll`: the payload is very likely Oodle | PC YOBJ inside | DDS (BC1/BC3/BC5/BC7 likely) | As 2K16, plus the payload compression. |
| WWE 2K20 (PC) | `bakedfile*.cak` archives (no `pac/ch`) | CAK; ships `oo2core_7_win64.dll` | PC YOBJ | DDS | As 2K19, different archive. |
| SvR 2006-2011 (PS2) | ISO | PS2 formats (VIF packets, palettized textures) | not YOBJ | 4/8-bit CLUT | Very low detail; not worth converting. |

**Preferred sources: the Xbox 360 era** (the owner has backups of all of them, 2026-11-30). Same console as WWE '13: big-endian
JBOY models, XPR2 textures, PACH/BPE packing, Bink video, budgets made for the same memory. Closest first: WWE '12 (one generation
from WWE '13), then SvR 2011, then SvR 2008 / SvR 2009, then SvR 2007. The PC 2K16+ games are the fallback for superstars no 360 game
has. The Hardys (Jeff and Matt) should be in the 360 SvR 2008 and SvR 2009 rosters (to verify in their string.pac), so the first new
adapter is a 360 one, not a PC one.
The owner's 360 images (read only, never modified): `F:\ROMs\microsoft_xbox360_w\microsoft_xbox360_w\` - SvR 2007, 2008, 2009,
2011, WWE '12, '13, 2K14, All Stars, Legends of WrestleMania (USA / Europe .iso). Not there: SvR 2010, 2K15 (360). Also extracted
copies: `D:\Games\svr2007`, `D:\Games\wwe decomp` (SvR 2011), `D:\Games\WWE 2k14`; 360 DLC packs `E:\...\wwe dlc`.
SvR 2009's disc (file list read 2026-11-30 with `D:\Games\wwe decomp\extract_xex.ps1 -IsoPath`, run from a copy elsewhere: it writes
next to itself): `pac\ch\chNNN.pac` (86 superstars, 3-digit ids like WWE '13: 102-195), `pac\evt` (entrances), `pac\edit` (create
modes), `pac\string.pac`, `movies\titantron\NNN.bik`, plist360.arc / .h; audio is **FMOD** (`sound\svr09.fev`, `*.yaf` banks), not
Wwise: entrance music is decoded from FMOD and re-encoded for WWE '13's Wwise.

## 2b. Existing community tools and knowledge (web research 2026-11-30; links are the sources)

| Tool | Author | What | Usable here? |
|---|---|---|---|
| X-Packer (9 ... 2019) | tekken57 | pac / PACH / texture inject, BPE / ZLIB, arc and def updates; 360, PS3, PC | Closed source: reference only. https://sf4mods.blogspot.com |
| X-Rey | tekken57 | YOBJ viewer, OBJ export / import, bone / skeleton inject, weights | Paid, closed, ended 2017. https://sf4mods.blogspot.com/p/x-rey.html |
| WrestleMINUS | pozzum | Container + compression browser: EPAC (old), EPK8 / PACH (2K15-2K16), HSPC / SHDC (2K17+); BPE, ZLIB, OODL (Oodle Kraken, 2K19) | MIT, open: the reference for the PC adapters' containers. https://github.com/pozzum/WrestleMINUS |
| blender_scripts | tekken57 | Blender helpers for 2K19 models (weights, bone renames, 7-influence limit) | GPL-3.0: ideas only (keep our tool's license clean). https://github.com/tekken57/blender_scripts |
| Wrestler-Importer | RyosSplitter | PS2 / PSP-era YOBJ skeleton reader | No license: reference only. https://github.com/RyosSplitter/Wrestler-Importer |
| YOBJ notes | tekken57 (2014) | header counts (bones, meshes, materials), 184-byte mesh objects, shader names `ch_skin`, `ch_gear` | https://sf4mods.blogspot.com/2014/05/yobj-model-format.html |

What the community found, which matches our limitations below:
- No public spec of the 360 (big-endian) YOBJ and no published bone list for WWE '13 / 2K14 / 2K19. **We have better than a spec:**
  `game/k14rdr/src/assets/jboy.h` / `jboy_parts.h` / `asset_load.h` (Jarrod, BSD 3-Clause, already in this repo) read 2K14 /
  WWE '13 JBOY models, skeleton nodes, planar vertex streams, skin palettes and textures, and the game's own loader is in the
  recompiled code to check against. The WWE '13 writer and the 360-era readers start from that.
- X-Rey's author: converting 2010 / 2011 models to 2K14 format "will not work in game", and general old-to-new conversion is
  "impossible" with a format conversion alone. So every source is rebuilt as a new WWE '13 model (mesh, re-rig, materials), never
  header-patched.
- Bone names differ by generation (WWE '13 `neck_base`, `head_base`; 2K16 `J_Hips`, `J_Head`); importing a foreign skeleton breaks
  bone ids. Ported models in the community run on the host game's skeleton and animations (inferred from the threads).
- 2K16 / 2K17 -> 2K14 ports that worked kept the host character's PACH and replaced only the model (`0000`), textures
  (`000A`, `000C`) and hair (`2710` / `2715`) parts - the same as k14port's "keep the WWE '13 template parts" (`kKeepW13`).
- Entrance files (EVP) changed format in 2K16 / 2K17: entrances are per generation (section 3, item 6).
- Console mods ship as replaced `ch*.pac` plus edited index / data files (`plist360.arc`, the def list, `misc01_Start.pac`,
  `strings.pac`, the save or a DLC catalog, re-signed). Our overlay + `roster_mods.cpp` needs none of those edits.
- Select renders: `SSFA`-`SSFD` folders, 256x256 DDS (k14port already writes them).

## 3. Genuine technical limitations

1. **Skeleton.** WWE '13's animations (every move, entrance, taunt) drive WWE '13's skeleton. A model from another generation must be
   re-skinned to it: map bones by name / rest position, move the vertex weights of bones WWE '13 lacks to their nearest WWE '13
   parent, re-bind in WWE '13's rest pose. This is what keeps every move glitch-free: the game never sees a foreign skeleton.
   Risks: shoulders / hips deform differently; long hair, coats, tassels lose their extra bones (they follow the parent bone).
2. **Face.** The face rig and its expression / lip-sync data differ by generation; a re-rigged face keeps the mapped face bones
   only. Expect fewer facial expressions than the source game.
3. **Budgets.** WWE '13 attires are ~650 KB of model data with textures up to 2048 px (XPR2). 2K15+ models carry several times the
   vertices and 4K textures: the converter decimates to WWE '13's per-attire vertex / part budget and downsizes textures. The game's
   character memory pools are fixed (360 sizes) even on Android: an oversized attire fails to load, so the converter must enforce
   the budget, not the device.
4. **Materials.** WWE '13 has a fixed set of character shader programs (skin, flex skin, cloth, gear, hair, eyes, ...). A source
   material is mapped to the closest one; effects WWE '13 has no program for (2K19's sweat / dirt layers, subsurface skin) are baked
   into the colour texture or dropped. The 2K14 renderer's alias table must know any WWE '13 program the mod uses (it already knows
   all of WWE '13's own).
5. **Cloth physics.** Havok cloth (coats, dresses) is authored per asset and per engine; it cannot be carried over. Converted cloth
   becomes skinned mesh following the body (no sway).
6. **Animations.** Source-game moves, entrances and taunts are animation data for a different skeleton and format (YANM revisions).
   Retargeting animation between generations is possible in principle but is a research project of its own; the first design uses
   WWE '13's animations only: movesets are mapped to the closest WWE '13 moves (by move name / category), entrances use a WWE '13
   entrance (another superstar's, or a Create-an-Entrance-style one), with the source game's music and titantron.
7. **Audio / video.** Entrance music: decode the source's Wwise audio to PCM and re-encode into WWE '13's Wwise format (k14port does
   the WWE '13 side). Titantrons: Bink 2 -> WWE '13's KB2d (k14port's `kb2d_enc`). Spoken names: the recorded names the
   game offers for created superstars, matched by name (game/src/announcer_names.cpp); a name that is not on those lists stays silent.
8. **Compression of the newest PC games.** If 2K18+ payloads are Oodle-compressed, decoding needs either the game's own Oodle DLL on
   the converting PC (one-time, local) or an open-source decoder; the output never contains Oodle.
9. **Save.** The roster's records live in the save (320-byte records); mod superstars are filled in memory each run, so removing a
   mod is safe, but anything the player edits on a mod superstar (attributes, moveset in-game) needs a test of how the save keeps it.

None of these needs another game at runtime.

## 4. Design

### 4.1 Character mod package (installable .zip)

```
<mod>.zip
  character.json        id request, names, source game, attires, moveset map, attributes, music / titantron / entrance choices
  pac/ch/chNNN.pac      the converted attires (WWE '13 format)
  roster.txt            generated from character.json at install (see 4.2) - not hand-written
  menu/...              select portrait / render (SSFA/SSFB/SSFC/SSFD entries, merged at install)
  sound/..., movies/... music bank entries, titantron (KB2d)
  LICENSE / CREDITS     who made / converted it
```

### 4.2 Slot allocator (launcher, at install)

`character.json` asks for an id; the launcher keeps `mods/ids.json` (id -> mod) and moves a new mod to a free id in 360-499
when two mods ask for the same one (renaming `chNNN.pac`, the menu entries and the record line). Shared files several mods add
to (menu.pac's icon list, chEtc's DAT / PRO records, music banks) are **merged** by the launcher from each mod's own entries,
never shipped whole, so mods do not overwrite each other. (Today k14port ships whole merged copies: fine for one mod, not for many.)

**Done another way (2026-12-01): the launcher merges at PLAY.** Mods still ship whole copies, and before the game starts
the launcher runs `libk14port.so --merge` (`game/tools/k14port/modmerge.cpp`) on the enabled mods, in load order, into
`files/mods_merged/` (the game puts it last in `REX_MOD_OVERLAYS` when its `for.txt` lists exactly the enabled mods;
`sig.txt` skips an unchanged merge, about 6 s otherwise on the Odin 2 Portal). Against the game's own files: pacs entry by
entry and nested PACHs part by part (motion banks > phases > move ids, select faces by id), WAZE / PRM part 0 / PRM part 5
(SMB) record by record; `Music.pck` object by object with the mods' streams added; `plist360*` regenerated for every pac
the mods provide (a stale one crashed the Hardys + the 2K14 superstars 80 s in). A later mod's new move under an id an
earlier mod's new move already has gets a free id of the same hundred (12 of the 2K14 mod's met the Hardys' moves09 ids),
a music carrier two mods rewire moves to a carrier no profile or roster uses (the 2K14 mod's 519 / 521 -> 333 / 344), and
`mods_merged/roster.txt` gives those superstars the new numbers (a later roster line for an id wins, `roster_mods.cpp`).
`mods_merged/moves.txt` lists every new move id no mod declares (the 2K14 mod's 252: without a line their grapples'
attacker part stood still, `mod_moves.cpp`), the base a WWE '13 move in the same motion banks.

### 4.3 Converter (`charport`, PC first)

One tool, one **source adapter** per game generation, one **WWE '13 writer**:

- adapters: `k14` (exists: k14port), `svr07` / `svr11` (360 EPAC/JBOY), `2k15-2k19` (PC YOBJ, DDS; HSPC payload decode), `2k20`
  (CAK). Each yields a neutral character: meshes, bones, weights, materials, textures, plus metadata (names, moves, music, video).
- rig step: bone map table per generation (`bones_<gen>_to_w13.tsv`), weight transfer, rest-pose rebind, budget / decimation.
- writer: JBOY + XPR2 + PACH/EPK8 (+ BPE), select pictures, `character.json`.
- a Blender round trip (export the neutral character as glTF, import back) so modders can fix weights by hand.

### 4.4 Community WWE '13 mods

Xbox 360 / PS3 WWE '13 character mods are replaced `pac/ch/chNNN.pac` files (same format as ours): they work as a mod folder today.
To add one as a NEW superstar instead of replacing one, the launcher's "Add as new superstar" renames it to a free id and writes its
record line (copy record = the superstar it replaced). PS3 pacs need the PS3 texture variant check (to verify).

## 5. Plan (after the base port)

1. Package format + slot allocator + merged shared files in the launcher; move k14port's output to it. (No new source game.)
2. Community-mod import ("add as new superstar").
3. First new adapter on one character: the Hardys from the 360 SvR 2009 (or 2008): EPAC/EPK8 read, that year's JBOY read, bone
   map to WWE '13, rig, budget, writer; check in-game: select screen, entrance, a full match of moves, no stretched joints.
4. More 360 adapters (WWE '12 / 2K15 first: closest), then PC 2K16+ (Oodle payloads, x64 YOBJ) only for superstars no 360 game has.

## 6. SvR 2009 -> WWE '13: what the files show (2026-11-30, tools in `game/tools/charport/`)

Source: the owner's `WWE SmackDown vs. Raw 2009 (USA, Europe).iso`, read only; extracted parts in the owner's
`E:\...\wwe13_tl\charport\svr09` (never in the repo).

- **The Hardys:** `pac\ch\chEtc.pac` CHAR/DAT names id 111 = Jeff Hardy, id 112 = Matt Hardy. `ch111.pac` holds attires `6F02`
  (ring) and `6F04` (entrance); `ch112.pac` holds `7002`. Attire entry names are `<id in hex><attire>`, the same scheme as WWE '13's
  `000<id><attire>`.
- **Container:** `EPAC` (u32 directory length at +4, 12-byte records `name4, offset/0x800, size/0x100` from 0x800; a record with
  size 0 opens a group; data from 0x4000) -> `PACH` -> `BPE `. No LZX layer (WWE '13 adds XCTD on top).
- **Attire parts (decimal ids), next to WWE '13's:** 0 body model (both), 10 texture pack (both), 11 (SvR) / 12-15 (WWE '13)
  more textures, 50 (531 bytes in both), 100 a PACH (both), 10000 hair model (both), 20000-30001 (SvR) / 20002, 40000 DUMY (WWE '13).
- **Texture packs: the same container in both** (`count, 0x100, 0, 0x10`, then per texture `name[16]`, `"dds\0"`, size, offset)
  holding DDS textures: they should copy over (names change: SvR `1102_color` vs WWE '13 `color`).
- **Models: the same JBOY lineage, one record layout apart.**
  - Same body header (mesh count / table at 0x40 / node count / texture-name count / node table / texture-name table).
  - Mesh record: 180 bytes (SvR) vs 184 (WWE '13). SvR has 3 vertex streams (no tangent stream), WWE '13 4; material name at
    +0x78 vs +0x7C; the rest in the same order (palette of up to 20 nodes, parameter count / list, index block, vertex count,
    bounding sphere).
  - Vertex data identical: S0 28 B (position, normal, colour), S1 8 B per influence (palette slot + weight), S2 8 B UV, the same
    triangle-strip index block. Tangents (S3, 12 B) are computed from positions / UVs / normals.
  - Materials differ: SvR `yBumpMap` / `yReflect` / `pMap` (~23 parameters) vs WWE '13 `yCh_skin` / `yCh_gear` / `yCh_Reflect`
    (~57 parameters). The converter takes each WWE '13 material's parameter block from a WWE '13 template attire and points its
    samplers at the converted textures.
  - Node record 80 bytes in both. Skeleton: SvR 142 nodes, Japanese body names + helper bones (`k*`); WWE '13 109 nodes, 3ds Max
    Biped body names, **the same face bone names**. Map: `game/tools/charport/bones_svr09_to_w13.tsv`. The converted skeleton keeps
    WWE '13's names and hierarchy (what the animations drive) with the source's bone positions (the superstar's proportions).
- **Still to learn before writing a model:** the `POF0` relocation list (the game turns offsets into pointers from it, so the
  writer must emit it), WWE '13's per-class parameter sets, and part 100's sub-pack (SvR `JUDE` entries; WWE '13 `0100.pach` /
  `0110.anim`).
- **Verdict:** no format barrier found for the Hardys. The work is a model rewriter (records, tangents, materials, skeleton,
  POF0) plus the existing k14port steps for names, select pictures, music and titantrons.

## 7. First in-game result: Jeff Hardy (SvR 2009) in WWE '13 (2026-11-30, Retroid Flip 2, our renderer)

**Works:** the converted body loads and plays WWE '13's own animations (the copied record's entrance, Del Rio's); the select
screen's mod page (RT) shows "JEFF HARDY, OVERALL 89"; the entrance name card reads JEFF HARDY; clothes, arm sleeves, belt, boots
textured correctly; no crash.

**How the test mod was made** (tools in `game/tools/charport`, the owner's pac tools in `wwe13_tl/ptools6`):
1. `iso_extract.ps1` the SvR 2009 `pac\ch\*` (read only) -> `unpack09.py ch111.pac`.
2. `convert09.py` each attire's body (6F02 ring, 6F04 entrance) onto WWE '13 ch322's skeleton / materials.
3. `build09.py ch322-unpack 111 work 02=<6F02 dir>,<body02> 04=<6F04 dir>,<body04>` -> `pactool.py pack` -> `ch111.pac`
   (both attires: with only the ring attire the game hangs on a black screen before the match).
4. **Add the new pac to the game's file index**: `plist.py add` on the title update's `plist360.def/.arc` and
   `plist360_4x3.def/.arc` (from `tu_x`), shipped at the mod's root. Without it the game hangs loading (a renamed, unchanged
   WWE '13 attire hung the same way: the index, not the model).
5. `roster.txt`: `111|322|Jeff Hardy|Jeff|457` (copy record 322, attire table id = id*10+1 = 0x457).
6. Mods only load in an `EXTRAS=1` build (`Features.EXTRAS`; the public build ignores mods).

**Open, in order:**
1. Face: the lower face / jaw deforms (chin pulled forward) under WWE '13's face animation; eyes glow yellow (the template's eye
   material on SvR's eye UVs). Next: compare the face bones' bind positions (SvR x10 vs the template), bind the face to Jeff's own
   face bone positions (move the template's face nodes) or weight the jaw-only helpers differently; give the eyes their own texture.
2. Hair: convert part 10000 (SvR hair JBOY, its own small node table) the same way; then parts 20000 / 30000 / 30001.
3. Skeleton fit: move the template's joints to the source's joint positions (neck / head differ by ~7 units).
4. Matt Hardy (ch112: one attire 7002; the entrance attire must be supplied: reuse 02).
5. Moveset / attributes from SvR 2009's CHAR/PRO + DAT (k14port's learn-the-field-map approach over shared wrestlers), entrance /
   music / titantron (SvR Bink titantrons -> KB2d; FMOD music -> Wwise), select portraits (SSF entries).
6. Shared index files (`plist360*`) are whole-file replacements: two character mods would overwrite each other's. The launcher
   must merge them at install (section 4.2) before more than one character mod can be enabled.

### 7b. Select pictures (2026-11-30, checked on the Flip 2)
`portraits.py` makes WWE '13's four pictures from SvR 2009's (DLC_HD.pac MENU/SSFA-SSFC, keyed by id, 256x512 / 256x512 /
256x256 DXT5): SSFA / SSFB 512x512 = the SvR chest-up picture x2, SSFC 256x256 = the SvR full render, the 64x64 grid face =
a forehead-to-chin crop on the select screen's grey. `menu13.py` adds them to an unpacked WWE '13 menuHD.pac (pactool) and
`plist.py replace` updates the index's menuHD record (the 4:3 index has no menuHD). Result: Jeff's render and grid face show.
Look: SvR's pictures are in-game-model renders at a quarter of WWE '13's resolution (WWE '13's are sharp photo renders); for
a closer match the official renders of WWE 2K18 / 2K19 (PC; HSPC containers, Oodle payloads, `pac/menu/win` + Chunk0.arc)
would be the source - not read yet.

## 8. The Hardys mod (2026-11-30, Flip 2): both superstars in, what is left

`game/tools/charport/charport.py mods/hardys.json` (WSL; was make_hardys.sh) builds one mod folder from the owner's SvR 2009 files: `pac/ch/ch111.pac` (Jeff, ring
+ entrance attire), `ch112.pac` (Matt; his one attire serves both), `pac/menu/menuHD.pac` (renders + grid faces for both),
`plist360*.def/.arc` (both added; menuHD's record regenerated), `roster.txt`. Output and the zip stay on the owner's drive
(`E:\...\wwe13_tl\charport\out\hardys`, `hardys.zip`); nothing game-derived in the repo. Needs a mods-enabled (`EXTRAS=1`) build.

Checked in matches: select screen (mod page, renders, grid faces, names, overall), full entrances, grapples and moves, no
crash; Jeff's hair, piercings, tattoos, sleeves; Matt's hair, camo pants, pads.

What made it work (in order of the bugs found on the device):
- file index: new pacs listed in `plist360*` (else a black screen before the match); both attires present;
- body size: the copied record's DAT bytes 0x2c-0x2f (runtime 0x28-0x2b) set to the template's (Del Rio): Rey's small values
  stretched necks and fingers; the record base is now Christian (276, 6'1", all-rounder);
- skeleton: the template's joints moved to the source's joint positions (not the pelvis / root / lower spine);
- helpers: k_jaw -> d_kuchi, k_throat -> Neck_x, kami* (hair) -> head; lips / cheeks / brows / eyelids -> head (WWE '13's
  expressions tore the source's mouth corners; the eyeballs rode the eyelids);
- region mask from the model's own UV layout (eyes / skin / clothing), SvR 'hand' groups (sleeves) as clothing;
- moveset by move NAME (SvR 2009 and WWE '13 move tables decoded, section 2) plus named finisher / signature slots.
  2026-11-30 (later): every WWE '13 field gets one of the superstar's own SvR moves that WWE '13's superstars have in that same
  field (same move family, else a WWE '13 move sharing half its name words; never in/out, front/back... opposites), so the
  game always takes it there: Jeff 179, Matt 184 of the 226 fields WWE '13 uses (was 66 / 72). The rest keep the record base's
  (Christian's), including the taunts (SvR's are the superstar's own animations, WWE '13 has none of them). SvR's DAT names
  are scrambled for many superstars, but both games share ids (104 Jericho, 123 Rey, 139 Cena...). Flip 2: a full match, Jeff
  wins by pinfall, no glitches seen.
- 2026-12-02, the Hardys' finishers showed NONE in the move-set editor: the spec's "Twist of Fate" was the first move by that
  name, 15592, a kind WWE '13 only has in 0x4a / 0x4c. Now a named move must be of a kind the slot takes (0x22 / 0x24
  signatures, 0x26 / 0x28 finishers, 0x3a the alternate finisher: grapples only, Jeff's Swanton Bomb showed NONE there), an
  exact name wins ("Twist of Fate 1"), and a move only the other gender's superstars have is left out (profile +4: 0x4eb9 a
  woman; "Twist of Fate 2" is Lita's). 0x2a is not a finisher copy (every WWE '13 superstar has a 60xxx move there).
  A save made with the earlier build kept the bad moves (only fields still equal to the copied superstar's are replaced), so
  the spec's per-superstar "was" lists them and roster.txt ends the moveset with "~off:value" entries: a save field holding
  one gets the new value (a player's own change is kept; an older app build stops reading at the "~"). Flip 2: Jeff Twist of
  Fate 1 / Swanton Bomb / Twist of Fate 1, Matt Twist of Fate 1 in all three, signatures unchanged.
- Brand (2026-12-02): runtime record 0x1c-0x1f, the same code in all 4 bytes: 0 Raw, 1 SmackDown, 4 Legend (Edge, JBL,
  Nash), 5 Attitude Era. Every ported star showed the copied superstar's SmackDown. The spec's "brand" (per superstar or
  for the mod; the Hardys: legend) goes in roster.txt field 10; k14port takes 2K14's own (DAT 0x6c-0x6f, the same codes:
  Hogan / Andre Legend, the Shield Raw, Sandow / Cesaro SmackDown, the retro versions Attitude Era). A 2K14 port made
  before this needs porting again for it. Flip 2: the select screen's superstar info shows each one's logo.

Left:
1. Done (2026-11-30, Flip 2): own entrance music and titantron. SvR 2009 music id (profile u16 114; 111 Jeff, 112 Matt)
   = entry id - 100 of `sound/music1.yaf` (SFAY: count at 0x18, table offset at 0x28, LE size / offset / header per entry;
   music2.yaf holds ids 202-238), each a RIFF WAVE with XMA (0x0165) -> ffmpeg -> PCM -> `music13.py`: WWE '13's own music is
   Wwise Vorbis (no free encoder), so the song becomes a big-endian PCM WEM and its carrier sound's source type PCM
   (0x00010001); free carriers are Play_MUS_0519-0578 (Jeff 519, Matt 521). Checked with a 1 kHz test tone in Jeff's slot: a
   sharp 1000 Hz peak in the captured mix during his entrance only. Titantrons: `movies/titantron/<id>.bik` (Bink 1, 320x320,
   29.97) -> ffmpeg raw YUV -> k14port's `kb2d_enc --yuv` -> the mod's `movies/titantron/<id>.bik2` (111 / 112 are free).
   Names carry the source year ("Jeff Hardy '09"): superstars will come from several games. The FEV's `4023_JeffHardy_0N`
   sounds are entrance effects, not music.
2. Done (2026-12-01, Flip 2): their own entrances. WWE '13 still has the SvR-era entrances of wrestlers it does not ship
   (pac/evt/EntranceNN.pac, EVP header name at 0x22): 535 "Jeff Hardy", 511 "Matt_Hardy", 701 "HardyBoyz" (team), plus
   variants 10<id>-14<id>. The spec's per-superstar `"entrance"` puts them in roster.txt field 7. Seen in matches: Jeff's
   (pyro, poses, ramp, ring) in Vengeance; Matt's complete in Vengeance, but in the Hell in a Cell arena the camera sat on
   the empty stage for ~22 s before cutting to him at the ring (the entrance's stage part for that arena; other wrestlers'
   played there). SvR 2009's own versions are close relatives: EVT (a motion block like m.pac: segment id N = WWE '13 EVZ
   part N, variants 0/5/10/15/20 = the part's motions `00VV0000`, part 0 the wrestler, 10 the camera) + EVP (the same
   "0FOP" event format, WWE '13 adds fields per record). Profile u16 116/117 = the SvR entrance id (4011 Jeff, 4012 Matt).
3. Renders: SvR's are 256 px in-game renders, upscaled; WWE 2K18 / 2K19 PC have sharp official ones (needs an HSPC + Oodle
   reader using the owner's own oo2core DLL).
4. Matt's back / shoulders look too bright in some light (skin shading); some jaw pull remains in big expressions.
5. Several character mods at once: the launcher must merge `plist360*` and `menuHD.pac` (today each mod ships whole copies).
6. Mods are off in the public build (`Features.EXTRAS`): shipping the Hardys means turning mods on for release, or a separate build.

## 9. Animations from SvR 2009: taunts (2026-11-30: one converted and played in the game)

What is missing without this: the Hardys' own taunts (SvR move ids 9594 Jeff; 9286 / 9750 / 9761 Matt), their entrance
motions, and 16 / 21 moves WWE '13 has no version of (WWE 2K14 has none of them either, so `mvwork/newmoves.py` cannot help).
Tools: `svrmot09.py` (reads SvR motions), `taunt09.py` (one SvR motion -> a WWE '13 motion record, written into a mot pac).

**SvR 2009 motions** (`pac/m.pac`, groups MOT / MVMT / MOTP / CAF; MOT D00 = the wrestlers' motions):
- A block (PACH entry): a 0x100-byte table, u32 count at 0x100, 16-byte entries (u8 part: 0 attacker / 1 victim / ...,
  u8 variant, u16 **motion id = move id**, u32 offset from the table end, u32 frame count, u32 0), then the records.
  (SvR 2011 has the same behind a 16-byte `YMKs` header.)
- A record is a stream of frames: a byte < 0x60 = that many empty frames; a byte H >= 0x60 = one frame's block of
  H - 0x5f bytes (H included). In a block: a byte >= 0x80 = an event group of (byte - 0x7f) bytes (sound / face / prop
  events, skipped); `7d dt` = full key: root position (3 little-endian floats, mm, Y down) + all 48 values;
  `0x50 + dt` = masked key: root position, a 24-bit little-endian bone mask, the masked bones' values; `7a dt` = the same with
  dt in its own byte; `7f dt` = root position only; `bone dt values` = one bone's key (bone < 21). A key's dt = frames to that
  bone's next key minus one (checked: every bone of the test motions lands exactly on its next key). Values: LE s16 angles,
  pi / 32768. 11,737 of 13,780 MOT records read through; the rest are face / hand / weapon / rule sets (other bone lists).
- The 21 animated bones and their value counts: root 3, koshi 3, mune 3, kubi 2, atama 3, then left arm (sakotsu 2,
  ninoude 3, kote 2, te 2), right arm (same), left leg (momo 3, sune 1, ashi 3, tsumasaki 1), right leg (same).
- Pose, read from SvR 2009's own code (`default.xex` from the owner's disc; the frame reader at 0x822FD948, the per-bone
  key reader 0x822FCC50, Euler to matrix 0x82437598, the per-bone type table at 0x827BD5C0, the mirror routine 0x822F93A0):
  - Each bone has a type byte, a mask of the axes its values turn about (1 x, 2 y, 4 z; 8 = one-byte values in the other
    packing): root, koshi, mune, ninoude, momo xyz; atama, ashi xyz; kubi, sakotsu, te **y z**; kote x y; sune, tsumasaki y.
  - Angle = s16 * pi / 32768; rotation `Rx Ry Rz` (row vectors) over the bone's axes, the game's own formula.
  - local = motion rotation, then the bind: `(Rx Ry Rz) * B`. Checked with the game's mirror routine (it swaps the sides and
    negates x z of xyz bones, z of kubi / sakotsu / te, x of kote): a motion mirrored that way is the exact mirror image
    only with this order (error 0.02 vs 120-275 the other way round, three motions).
  - Timing: a key's dt counts 2 game ticks per frame (the reader doubles it): SvR frames are 30 fps. WWE '13's motion frames
    are 60 fps (the 151-frame Christian 1 taunt plays in ~2.5 s), so the converter writes 2 frames per SvR frame.
  - The first reading (2026-11-30: all two-value bones x y, `B * A`, one WWE frame per SvR frame) bent the collarbones,
    wrists and neck the wrong way and played twice too fast: "Jeff's taunt doesn't look right".
  Bodies are in 10 cm units (thigh 4.35 vs WWE '13's 43.5).

**WWE '13 motions (YANM)**: the format is the one our 2K14 reader decodes (`game/k14rdr/src/assets/motion.h`, reference
tool `tools/assets/yanm.py` of the 2K14 port): node hash `h = rotl7(h) ^ c` over the WWE '13 node name, tracks with flag
bits per component (bit 14 coarse byte Euler pi/128, bit 12 fine pi/4608, multiplied as quaternions coarse * fine; bit 8
position: scale, base, s16 running steps; ...). mot06.pac ZMVM BASE bank 45 holds the taunts, each in two slots: the even
slot BPE-packed (often the "indirect" form), the odd slot ZLIB (direct form).

**Writing one** (`taunt09.py`): per frame the SvR pose is run through forward kinematics, each bone's world rotation change
from its bind pose is carried into WWE '13's axes (both are Y down; the turn between them is snapped to whole axes) and put
on the WWE '13 bind pose, then made local along WWE '13's own hierarchy. Record = the replaced record's name table and event
chunk (YAT2) + a new direct-form YANM: a coarse + fine track per Biped bone, `Bip` also a position track (an offset on the
bind position, as WWE '13's taunts store it: ~+7 for a stance), and two still tracks the game's own motions always have.
Rules learned on the device:
- Without a `vector` track (the model's root node) the wrestler plays the motion turned 180 degrees. Written all zero.
- The even slot must stay BPE-packed: the game reads it as BPE without looking at the tag (a ZLIB part there crashed the
  BPE decoder, sub_82B29CA0, on entering the move-set editor).
- Test: Creations > Move-Set > a superstar > Standard Actions > Taunts, pick the taunt, X = preview.

Result: Jeff's taunt (9594, 61 frames) in place of "Christian 1" (37120) played facing the camera, smooth, no broken joints
(2026-11-30, Flip 2). With the reading from the game's code (2026-12-01, 121 frames): hands cupped at the chest, arms out
palms up, then a low guard, in about 2 s, on the Flip 2.

**New move ids (2026-12-01): working in the move-set editor.** `taunt09.py` adds moves instead of replacing one. A new
id needs four things:
- its motion in both slots of the id's pair (mot06 ZMVM BASE bank 45, slot 2 * (id // 100 - 370) (+1));
- copies of the base taunt's move-database records (m3 PRM subs 0 1 4 6 + LE twins; sub 4's events in the id's hundred
  segment, frames scaled to the new length);
- its move record (misc WAZE: name, id; placed by name);
- **its preview script in `pac/menu/mvMot.pac`** (group MTDA, entry WAZA: a PACH keyed by move id, 3,385 entries, one
  per move the editor can show). Each is a BPE-packed PACH {0: BPE-packed text}, lines of "frame,actor,command,args":
  `show`, `posi x,y,z`, `dire`, `motn <motion id>,...`, `sdef`, `flag`, `ladr` / `lpos` (two-person moves), `<frame>,0,quit`.
  Christian 1's: show, posi 0,-12000,0, dire 90, motn 1700 (a stance), then motn 37120, sdef, flag 1,1,0, quit at 360.
  Ours is the base's with the motion id swapped (quit no earlier than the base's). Without it the editor's preview of
  the move shows an empty ring. That was the whole problem: every earlier test lacked it. Found through the loaders'
  names in the executable (`/MTDA/WAZA`, in the DLC menu packs `mvMot_dlc0N.pac` too); `cavMot.pac` has the same
  layout for another menu (MTDA/CAV).
Checked on the Flip 2 (charport build): "Jeff Hardy '09" (37422) and "Matt Hardy '09 2" (37424) play in the editor's
preview, and Christian 1 still plays its own taunt. The new ids sit in each Hardy's taunt fields 0xb-0xe (roster
patch keys 16 18 1a 1c), now on by default (`"taunts": false` in the spec leaves them out). Jeff: Matt Hardy '09 1,
Taunt Diva '09 5, Jeff Hardy '09, Taunt Diva '09 4; Matt: Matt Hardy '09 1 / 2 / 3 / 2.
Not checked yet: a taunt in a match (the CPU opponent attacks before a taunt can be pressed).
Ruled out before the preview script was found (kept for the record): the motion, the id range (371xx too), the move
database, the record name, the move record's place, the motion count, nolu.pac LIFT.
**Moves (2026-12-01, `moves09.py`: work in progress).** A new move = a copy of the nearest WWE '13 move (the base) under a
free id, with SvR's motions in it. Learned:
- A motion record holds every (phase, role) of a move: u32 part count at 0x48, the id as text at 0x4c, 40-byte part
  entries from 0x70 (name "PPPPRRRR" = phase, role at +4; offset of the part at +36); each part YANM + POF0 + YAT2 +
  POF0, 32-aligned. SvR uses the same scheme (block variant = phase, part = role), so moves map across one to one.
- YAT2 (each part's events): u16 1, u16 count, u32 table offset, u32 data offset; entries (u16 frame, u16 data
  offset, u16 events, u16 0); the last group, at the length - 2, ends the motion. Not rescaled, a longer motion froze there.
- Placement: WWE '13 keeps both parts in one frame, the victim at the origin, the attacker in front (-z) facing it.
  SvR keeps each part in its own frame (actor facing -z), the two frames facing each other 150 cm apart: attacker =
  SvR attacker turned 180 degrees + (0, -150), both less the victim's start. Fitted on ~10 moves WWE '13 kept from SvR
  (lengths exactly 2 x SvR - 1; e.g. Double Underhook Lock, Suplex 5, Celtic Knot: within 2 cm).
- Size: a key every frame made a 135 KB record the game would not play; keys are now thinned (interpolation stands
  in, 0.2 degrees / 0.5 cm), 3x smaller. WWE '13's own records stay under 62 KB (even slot) / 168 KB (odd).
- One move's motion sits in several groups, each loaded in its own context (Arm Drag 1: mot00 ZMOT/CA01, mot03
  ZMBS/CA01, mot05 CAV/MOT5, mot07 ZMVM/APR1, mot08 ZMVM/SPE1, ABL1); the move-set editor reads mot06-08.
- Grapples also have rows in PRM part 5 ("SMB", little-endian 20-byte rows keyed variant << 16 | move id, kept in
  move id order: the game searches them): frame windows -> e.g. reversal 36060. Copied, inserted in id order (rows
  appended after the base's left the move standing still).
- **The motion set (needs the runtime):** before a category's groups load, the game builds a 64 K bitset of the move
  ids whose records it keeps (sub_828F3630 / sub_828EE328 -> sub_82460C20(id, set)) from id lists and ranges written
  in its code (~1440 ids: grapples listed one by one; strike and taunt hundreds whole, which is why those worked), then
  sub_8235B488 turns it into the category's table (12-byte entries, record pointers at +4 / +8). A record whose id
  is not in the set is dropped. game/src/mod_moves.cpp: after either builder, each id of a mod's `moves.txt` ("<new
  id> <base id>") is set wherever its base's bit is (set everywhere, the attacker's part did not play: the new id
  also sat in tables with no record for it). Found by reading the recompiled code and a diagnostic hook
  (WWE13_MOD_MOVES_DIAG=1 logs where the ids land and whether their records were found).
- Result on the Flip 2 (2026-12-01): Jump Spin Back Kick (SvR 3241 on Back Kick 40633) and Arm Drag Leg Drop (5340
  on Arm Drag 1 50322, new id 50292) play in full in the editor's preview (lock-up, arm drag, leg drop). Not tried
  in a match yet; a mod with grapples ships mot00/03/05/07/08 (~250 MB).
- Testing note: the editor ran at 4-8 fps on the Flip 2 during this work, so scripted button presses needed ~0.45 s holds
  there, and 0.15 s in the fast menus (longer ones auto-repeat). The cause (found 2026-12-01): the battery was at 1 % (the
  PC's USB port gives 500 mA, not enough to charge while the game runs), Android isolated the 4 big cores, and the game
  pinned itself to cores 3-7 - so it ran on core 3 alone. perf_hint.cpp now picks the big cores by speed and skips
  isolated ones (all 4 little cores then: demo 4-5 -> 14-18 fps); keep the Flip 2 on a charger when measuring.
- Several "missing" moves exist in WWE '13 under the same name in other categories: Lucha DDT (56054, corner), Leg
  Breaker (55211).

**What a match needs of the two records (2026-12-28, `matchfix.py`).** Read in the game's code: the even slot's record starts the move at
once (35,840-byte buffer, unpacked without a size check), the odd slot's comes from the background and takes over at the same frame
(133,120 bytes). So:
- both slots: the same motion, the same events (YAT2). In all of WWE '13's own pairs looked at they are byte for byte the same;
- the even one small. WWE '13's own are the "indirect" form (byte 1 bit 1 set, the count = one of 7 track templates in the code, table at
  0x82014470) or the direct form with coarse tracks only (flags 0x4000 / 0x4100, e.g. 40708, 42007): matchfix writes the second kind;
- a two-person phase equally long for both roles (the shorter motion holds its last pose), one time scale for both roles' events;
- taunts in every bank their base is in: mot00 ZMOT CA03, mot03 ZMBS CA03 (bank 45), mot05 CAV MOT1 (bank 0), mot06 ZMVM BASE (bank 45);
- a taunt's end event (0xfe) at its own length - 2, not the base's;
- the first track (rotation, still) is the node `base_a`, in the victim's part `base_b`, as in all of WWE '13's own.
Taunts made so play in matches (Flip 2, 2026-12-28). Converted moves for two from their first frame still stop in their last pose: HANDOFF.md.
`python3 matchfix.py <mod folder> <out folder>` does this to a finished mod; charport.py runs it by itself.

**All of a superstar's moves (2026-12-01, charport).** moveset09.py now also lists the superstar's own SvR moves that did
not get into the moveset (not his taunts):
- WWE '13 has the move by name (Suicide Dive, Lucha DDT, Northern Lights Suplex 2, Leg Breaker, Reverse Atomic Drop 1,
  Snapmare & Dropkick): it goes in as it is, in a free field that takes it ("put").
- Else a new move ("new"): moves09.py copies a WWE '13 move (the base) with SvR's motion. The field and base are picked
  by situation: a field's moves' id hundreds (front grapple 500-503xx, running 420xx, corner 56xxx, ...) against the SvR
  field's (the WWE '13 moves of the same name the SvR roster has there), then the field's move most like it by name.
  Name likeness alone crossed kinds (Belly Stomp onto a belly-to-belly suplex), and SvR and WWE '13 often file the same
  name under different situations (Double Underhook Suplex: SvR rebound, WWE '13 corner). Where the pick is still wrong
  the spec names the base (`move_bases` in mods/hardys.json: 8).
- moveset09 lists up to 6 candidate bases per move; moves09 takes the first SvR's motion fits, else leaves the move out:
  the base's parts (phase, role) must be in SvR's motion; SvR's motion must be one move (Matt's Piledriver, 2803, is 31
  variants, the first a 42-frame piece); the two wrestlers' start distance within 60 cm of the base's. The last caught
  Double Underhook Suplex (SvR: an Irish whip rebound, the victim runs in from 2.4 m) on German Suplex 5 (1.5 m): it
  froze with the two apart in the editor.
- Free field: not one holding a move by its own name, a named finisher / signature, or another new move.
- charport runs moves09 once for all superstars on top of the taunts' pacs, puts the new ids in the fields, adds the
  changed motion pacs to plist360 and writes moves.txt.
- Commentary (charport/commentary.py, 2026-12-02): the commentators know a move only from pac/sound.pac's part 300, so a
  new id was silent. Each new move gets its base's row of entry 17 (the commentary groups: generic calls for its kind),
  and the base's superstar-0 rows of entry 12 list 41 (the move's name said out loud) only where the base's last name
  word is in the new name (Neckbreaker 8 -> Extreme Neckbreaker Drop yes; Half Nelson Suplex 1 -> Full Nelson Face
  Buster no). Hardys: 21 of 23 get calls, 4 also the named call (Slide In's base and Jump Spin Back Kick's id have none).
  The pac grows by about 1 KB unpacked; charport adds it to plist360.
- Moves with no free field of their kind stay out (the field holds an exact SvR move already), e.g. Matt's Belly Stomp,
  SS Boston Crab, Diving Moonsault 1; Jeff's Extreme Twist of Fate, Dragonrana Pin.
- Hardys build (2026-12-01): 23 new moves (Jeff 12, Matt 11) and 8 WWE '13 moves placed as they are. Left out: SS
  Surfboard Stretch and SS Chin Lock (no motion in m.pac MOT D00-D02: SvR's submissions live elsewhere), Piledriver (a
  variant set), Stomping Mudhole, Flipping Slam, Double Underhook Suplex, Forearm to Back, Dash Elbow, Double Dropkick
  (start distance: no base of their situation). The mod ships mot00/01/03/05/06/07/08 (569 MB with the music).
- Checked in the editor's preview on the Flip 2: Elbow (on Back Elbow) and Gordbuster 2 (on Neck Lock Suplex) play in
  full. The others are not looked at one by one yet, and none in a match.
