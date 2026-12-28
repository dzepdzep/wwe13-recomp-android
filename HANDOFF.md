# Handoff: WWE '13 Android port, porting 2K14's renderer (for Claude Code)

Written 2026-11-29 at the end of a Cowork session. Branch `k14-renderer-port`, based on the public release
v1.0.6 (commit 7e1b7a3 of github.com/dzepdzep/wwe13-recomp-android). Nothing in this branch is pushed or released.

## FOR THE OTHER PORTS (WWE All Stars, UFC Undisputed 3): what to take from WWE '13

Written for the chats working on the owner's other ReXGlue ports, to reuse what worked here; they do not continue this port.
All paths are in this repo (`D:\Ports Work\WWE 13\wwe13-recomp-android`). Measure each change on the Retroid Flip 2 before and after,
keep only what helps without picture glitches. UFC Undisputed 3 is Yuke's (the same engine family as WWE '13 / 2K14), so the
2K14-renderer items (C) can apply there; WWE All Stars is a different engine: the SDK / app items (A, B) only.

A. Speed and pacing (any port on this SDK)
1. 60 fps blocker, the music player's sleeps: `sdk/src/kernel/xam/apps/xmp_app.cpp` (XMPGetStatus 1 ms / XMPGetPlaybackController
   10 ms on every call off the main thread; here: sleep only when the same thread repeats the call within 2 ms). Find thread waits
   with `simpleperf record --trace-offcpu --call-graph fp` through `run-as` (debuggable APK).
2. Honest FPS: SurfaceFlinger's frame times (`dumpsys SurfaceFlinger --latency <SurfaceView layer>`), not the game's flip count;
   `StartFrameStats` in `game/src/native_settings.cpp` and the FPS counter on presented frames.
3. Dead wiring: settings read by name that no build defines, per-frame refreshes never called. Here 2K14's switch table
   (`rdr_sw::RefreshFromCvars`) was never refreshed and 34 of its switches were undefined: `game/src/d3d_layer_glue.cpp`
   (VdSwapOverride, ApplyK14RendererChoice), `game/src/k14_cvars_switches.cpp`. Log what each subsystem really sees at runtime.

B. Features (any port)
4. PlayStation button icons: `game/src/ps_prompts.cpp`, `game/src/ps_prompts_small_data.h`,
   `game/tools/ps_prompts/make_ps_prompts_small.py`. Hook the game's texture unpack, match icon textures by size + pixel hash, blend
   our own artwork, re-encode DXT5. Find them by dumping every unpacked texture (`WWE13_DDS_DUMP`); check in-match prompts too.
5. 480p / 576p without zoomed menus: `game/src/scene_resolution.cpp` (the menus' own scene-size request kept at 720p, by caller) and
   the SDK's 2D constant remap `wwe13_ui_c0_remap` in `sdk/src/graphics/vulkan/command_processor.cpp` (UI vertex shaders' c0
   rewritten from 2/w,2/h to 1/640,1/360).
6. Launcher switch for an optional renderer / feature: `android/apk/java/com/toni/wwe13/Features.java`, `LauncherActivity.java`,
   `android/apk/build_apk.sh` (an env variable the app reads in OnPreSetup).

C. 2K14's renderer in a Yuke's game (UFC Undisputed 3)
7. Address mapping 2K14 -> this game: `tools/k14port/` (`mapall.py`, `fmatch.py`, `simcheck.py`, `rest_map_v2.tsv` style output;
   check every mapped function's listing by hand before hooking it).
8. Shader aliases (the game's own programs -> 2K14's fx variants): `tools/k14port/shader_match.py`, `w13_shader_alias.tsv`, built
   in by `game/CMakeLists.txt` (WWE13_K14_ALIAS_BUILTIN) and read by `game/k14rdr/src/renderer_adapter/w13_shader_alias.h`.
9. Owner mode (their renderer presents): `game/src/wwe13_app.h` (OnPreSetup / OnPostSetup / OnCreateImmediateDrawer),
   movies = the plane flush hook in `game/k14rdr/src/d3d_textures.h`, the ImGui overlay = `renderer_adapter/overlay_drawer.h`.
10. Draw origins (needed by 2K14's per-object switches): `game/k14rdr/src/draw_origin_w13.h` (+ the op-15 hook in
    `game/src/crowd_options.cpp`).
11. CPU-written vertex buffers (cloth, anything rewritten in place): 2K14's reader re-reads a buffer only when told. Port the vertex /
    index buffer unlock report: `game/k14rdr/src/vb_unlock_report_w13.h`. Without it the Undertaker's cloth coat was invisible.

## NOTES 2026-12-25 (Flip 2 tests of the crowd build)
- test5 on the Flip 2: Backstage Brawl + matches after it no longer crash (both renderers); multi-wrestler shadows option works
  (6-man: 58-60 fps with the 2K14 renderer, 30-34 without). Heap 11 free KB: 5847 at boot, 3126-3255 after a Backstage Brawl,
  then 2962, 2864, 2864: something stays. "heap 11 holders" lists (heap_diag.cpp, at each relayout) name it.
- test6 on the Flip 2: 30-man Rumble (hung loading in test5) runs, 2 x 5 min, 58-60 fps. A random entrant's model file was
  missing (/EMD/00019600 = the 2K14 mod's King Kong Bundy); the loader (sub_82B1F160) queued a 0-byte read that never ends.
  Another model stands in now (sub_82B398A0, "[wwe13-file]" in the log).
- Why such entrants exist: the test APKs were public builds (no EXTRAS = no mods), the save still lists the mod's wrestlers.
  AJ Lee's bald model in Create-a-Moveset is the same (mod wrestler 298). Test the owner's modded setup with EXTRAS=1 builds.
- test7 (EXTRAS=1 build, mods on): mod wrestlers right in matches, no missing models. One of two Rumbles crashed (read of guest
  0x00000AE8 in sub_826D3228 = script function GetSex; the slot was empty). script_empty_slot.cpp gives 160 script functions the
  game's own "nobody there" answer ("[wwe13-script]" in the log). Not tied to mods. NOT device-tested yet.
- Mod Divas are men to the game: record byte 0xfc (copied from Del Rio). test8 / test9 looked at profile bytes 0x260 / 0x264 and did
  nothing: sub_825BE210 builds an object from the record (+36, +356) and the profile (+676), and GetSex reads the object's 608.
  roster_mods.cpp EnsureSex now sets 0xfc, 0xfd (build) and the moves left from Del Rio from a stock Diva, by name. NOT tested yet.
- test10: Flair as entrant 3 and random Rumbles do not hang. Owner: Jeff Hardy and Layla get stuck in a match (slot 0 act 20152 frame
  45/30, slot 1 act 20050 frame 26/2). Maybe Layla loading as a man; NOT proven. Mods off: two referees wrestled a Rumble = our stand-ins
  for missing mod wrestlers (nearest id); now the nearest playable superstar of the same sex. After the title screen no mods page and
  padlocks: the select grid was probably outside the searched range (wide search added; NOT tested). The ring announcer: see
  the next line.
- Announcer (2026-12-26, owner's idea): game/src/announcer_names.cpp gives mod wrestlers the recorded names the game offers for created
  superstars, matched to the roster.txt name. test12 was silent because it read the created-CHAMPIONSHIP names (announcer data +156).
  The real lists are in /ENEX/LSD (object sub_8283A5A0, 19 lists of 6-byte entries at +124, counts at +200): list 18 = ring announcer
  parts (the key is the place in the list), list 5 = commentators' names (id for them = 1000 + the entry's number, sub_829D3900 /
  sub_829D39F0). Loaded once on the character select screen. Log: "[wwe13-announce]".
- test14 (laptop, Flip 2, 2026-12-26): the labels came back empty and the code asked again (and logged) on every call: 17,556 log lines,
  matches at 11-21 FPS. OUR BUG. Texts come in sets per game mode, /SDB/<set><language> (sub_8235AF30, "%s%02d%02d", language =
  *(*(0x835C5D7C))), a PACH of up to 14 banks (u32 marker, u32 count, count * {offset, length, id}, little-endian); the labels' set is not
  loaded on the select screen or in a match. test15 reads the sets itself, once, until the labels are found, and never asks again.
  Entrances were 58-62 FPS, music switch lines ok, save unchanged, women fixed, no crash.
- Mods page not changing after a return to the title (test14): the grid rows are now taken from the select screen itself (table at screen
  + 56772: +76 = 2 loaded, +88 which grid, 12 bytes each from +48 {columns, rows, row pointers}) and patched right before the cells are
  made (sub_82776610). The "54" the search looks for is only the heap the rows were allocated from. In test15, NOT tested on a device yet.
- Two Laylas in the Divas list are the game's own (80) and the 2K14 mod's (228); not a bug.
- Button icons (test16, 2026-12-26): the "press A" of a grapple struggle (owner's description) stayed Xbox. The swap and the dump skipped
  textures under 64x32 / not DXT, and saw only three load paths. Now every 2D texture passes sub_82ABE0B0 (object name at +16, r5 data, r6
  size): known icons are swapped there too, and every small texture is compared with the Xbox buttons of the game's OWN sheet
  (ps_prompts_match.h: shape + letter), mip levels made again. Log "[wwe13-ps] ... Xbox button found" / "looks a little like" (near
  misses: lower the limits only with those numbers). WWE13_DDS_DUMP now also writes named_<texture name>_<w>x<h>_<hash>. Tested on a PC
  with drawn buttons only; NOT with the game's textures and NOT on a device.
- test15 / test16 on the Flip 2 (laptop session, 2026-12-26): 1087 + 109 names loaded (text set 5), 60 FPS in matches after 3 minutes,
  26 announce log lines in the whole session, mods pages change also after a return to the title, "HOLD A KICK OUT" now a cross, nobody
  stuck in a 6-man, save unchanged, no crash. Search differences on real icons 2.8-13.6 (limit 26). Open: the grapple-struggle prompt was
  not reached (four 32x32 icons that were skipped before are now swapped), the first RT press on the select screen is lost once, the
  cursor box is not on the named wrestler in the Divas tile (maybe the game's own way: compare with mods off), a Rumble, all sound.
- The APK now carries the licence texts (assets/licenses); v1.0.8 before this did not have Jarrod's.
- Hardys' hair / Jeff's leather-like tank top: the highlights of the template wrestler's materials (convert09.py copies them). The strands
  are as light against a dark background as over his neck, so it is not skin showing through (that idea, test17's triangle order, was
  wrong and is reverted). New: game/tools/charport/shine.py lowers the highlight numbers in a finished chNNN.pac (hair g_f4SpeCol1/2,
  clothing g_fSpecLev / g_fSpecLvBase; default x0.3 / x0.35). Tested on a made-up file only; the right factors are to be chosen on
  the Flip 2, then put them into convert09.py. The 2K14 superstars bring their own hair material: not touched.
- Shine (2026-12-27): version A (hair x 0.3, clothes x 0.35) picked from SHINE.png and built into convert09.py: newly converted wrestlers have
  it; shine.py is only for files converted before (never run it twice: the factors multiply). The Flip 2 has A for 111 / 112.
- Converted hair (2026-12-27): yCh_Aniso_trans / yCh_trans take their OPACITY from the normal map's alpha (blue = shine strength); on
  every other material that alpha is the gloss. SvR 2009 has the hair's opacity in the colour map's alpha: Matt's long hair was drawn at
  14-24 %, Jeff's at 6 % (Triple H '99, ch358: 75-80 %). game/tools/charport/hairalpha.py copies it over (finished pacs; build09.py does it
  for new ones). On the Flip 2 (2026-12-27, two matches, 58-62 FPS): full hair on both,
  no gaps, no flicker; a thin bright outline on dark backgrounds. That is the rim light, which the shader scales by the same blue channel
  (Triple H 0.15, a conversion 1.0): hairalpha.py now sets it to 0.15 and shine.py's hair factor went from 0.3 to 2, so the shine stays
  the approved one (0.6 x 0.15 = 0.3 x 0.3 x 1.0) and the rim drops to a quarter. ch111 md5 5a89951f, ch112 471eb4a0: NOT yet seen. A changed pac must keep every
  entry's place and size (the game reads them from plist360.arc): shine.rewrite does.
- Converted skin (2026-12-27): the shader draws highlight = gloss (normal map alpha) * (g_fSpecLev * lobe * vertex grey + g_fSpecLvBase *
  lobe 2); the vertex alpha is the share of the wrinkle map. The game's skin vertices are (A 0, grey 50), a conversion's were white: five
  times the first highlight, and our flat wrinkle map at full. Matt's gloss was 0.157 (Triple H '99 0.08). game/tools/charport/skin.py
  sets both (also in convert09.py / build09.py). ch111 md5 7f35d77f, ch112 746d4d37 (with hair and rim fix). Seen in test20 (2026-12-28): less shiny, not too dull; a thin light edge stays on top of the hair.
- test20: after a page switch the select screen shows the name / picture of the superstar now under the cursor (roster_mods.cpp
  ReselectCells: the game's own two steps of a cursor move, sub_82794F90 + sub_827983B0). Works in test20 (picture blank ~0.15 s). After the Divas box: see below.
- Crowd signs: a superstar's record 0xfe-0x105 are his 4 sign pictures (id*10+1..4) in chEtc.pac CHAR/DSBD; 16 signs a match, table of
  (picture, superstar) at 0x8347C578, general ones 6001-6151 / 7001-7151. Mod wrestlers have the numbers, no pictures: those signs copied
  the first loaded one or stayed without a picture (perhaps the grey rectangle below). crowd_signs.cpp gives them general pictures
  ("[wwe13-signs]" in the log; test20: no blank grey signs). Open: the wrestlers' own pictures (SvR 2009 / 2K14 chEtc.pac may hold them under
  the same numbers) added to CHAR/DSBD of the mod's chEtc.pac.
- New moves and taunts in matches (2026-12-28, found in the game's code and the mod's records; test21 on the Flip 2: taunts work, new moves still freeze, see the next point). An id has two
  records a bank: the even slot's (BPE) goes into a 35,840-byte buffer at once and starts the move (sub_8235CD98, no size check), the odd slot's
  (ZLIB, 133,120-byte buffer) is read in the background and the running motion goes on with it at the same frame (sub_823845D8). In the
  game's files both are one motion with the same events, and the two wrestlers' motions are equally long. Ours were not: (1) the even slot
  held the base's motion -> a move began as one and jumped into another, of another length; (2) the two wrestlers' lengths differed (e.g.
  287 / 255) and each one's events were scaled to its own; (3) taunts 37420-37425 were only in mot06 (the editor's), not in mot00 CA03 / mot03 CA03 /
  mot05 MOT1 b0 where matches read them, 23-96 KB in both slots, their end event left at frame 151 of up to 513. That (1) / (2) are the freeze is
  the likely reading, not shown yet. game/tools/charport/matchfix.py repairs all of it in a finished mod (<mod> <out>, no SvR files;
  a second run changes nothing) and charport.py runs it for new ones. Checked here on the mod's own records: exact records within 0-0.4 degrees,
  quick ones ~2 (coarse keys only, as WWE '13's), even <= 20 KB, odd <= 48 KB, the game's own records untouched.
  The log now has "[wwe13-motion]" lines (start, change to the exact record, lengths) for mod ids. Still off without WWE13_MOD_NEW_MOVES=1.
  Earlier (2026-12-01) the converted record in BOTH slots stopped in the grapple's start too; the unequal lengths were in it then as well.
- New moves, test21 (2026-12-28, Flip 2, WWE13_MOD_NEW_MOVES=1): taunts start in all 4 directions for both Hardys (none in test20). 42062 (a strike, then
  two-person from its second phase) ran through; 54043 (Extreme Neckbreaker Drop on 54004, two-person from its first frame) played to its
  last pose with both records right, and then nobody left it (97 s, buttons dead, crowd and 60 FPS go on; no match script runs any more).
  So the two reasons above were real faults, but not this freeze. Cause still OPEN. Ruled out: missing rows (move database, SMB, RTI: all there),
  the length (81 / 58 = the end events, frames run past them), blend and position correction (used up over half the rest of the motion),
  id lists in the code (54004 only in a sound list), track order (looked up by name).
  "Is the motion over?" = sub_823BCC80 (player vtable 0x82012690 [5]): blend done, |+464| and |+472| <= 0.01, frame - step > length.
  Found on the way: the first track of every motion is `base_a`, in the victim's part `base_b` (node_hash; 0x1e796cf7 / 0x1e796cf4). All of the
  game's own have it so; ours had base_a in both. Fixed in taunt09 / moves09 / matchfix (one byte a victim part). That 42062 had the
  same fault and ran through speaks against it being the cause.
  test22 (NOT yet run): mod_moves.cpp logs start, end and who asks "over?" for the mod's moves and the ones they copy, ends a mod move
  that does not count as over 30 frames after its end (WWE13_MOVE_NET=0: off), and dumps the player's and wrestler's words at the end
  ("[wwe13-words]", to compare a game's move with ours). WWE13_MOD_NEW_MOVES=3: the base move's id with the new motion: runs through -> the id
  is at fault; freezes -> the motion's data is.
- New moves, test23 (2026-12-28, Flip 2): THE NEW ID IS AT FAULT, not the motion.
  Mode 1 (new ids): 42062's two-person phase ran to its last frame, "over?" was answered yes, wrestler +324 was set, nobody left. Mode 3: 50483's
  motion under its base's id 50320 ran to its end (276 / 259 frames) and both left it like any move. The other five moves of that run show
  nothing: "255 frames" is the game's constant for "no such motion" (0x82003634); no moveset named the new ids, so the match had not kept
  them, and mod_moves.cpp took 255 for a length. Which lookup by id keeps a wrestler in a two-person move is still not found (candidates: the
  0xFE event at the end of a motion, sub_8259F700(id, phase), called in sub_82398D60).
  So the converted moves now go the other way round (mod_moves.cpp, WWE13_MOD_NEW_MOVES=3 or 4; NOT yet run on a device):
  the moveset and all rules keep the WWE '13 move, only a mod wrestler's motion is the new one. (1) sub_8235B488: the motions of the new
  ids are kept where the base's are. (2) sub_823824B0 returning 0 = not there: the move's own motion plays, and the log says "IS NOT LOADED".
  (3) Who gets it: superstar = wrestler +44 / 100, from roster.txt's moveset; role 0 decides, the partner follows. (4) sub_8235C8A0 (length
  of a motion) gives the new one's. (5) Mode 4 only: the timed events are the converted move's row (sub_821F8D30 inside sub_82398D60 / sub_8252B630);
  with mode 3 the base's hits come at the base's frames, and a shorter motion can end before the last ones.
  Default is still 0 (off). If mode 4 runs clean, make it the default.
  Jeff's roster line names only the WWE '13 moves, so he gets the first converted move made from each (log "superstar 111: 54004 looks like
  54043"). Also fixed for every mode: the moveset has 22 more move fields at 0x20c-0x237 where Matt's 50603 / 54045 stayed under their new
  ids with the switch off (a freeze waiting to happen); they are replaced by their bases now, in an existing save too.
- **New moves, the likely cause of the freeze (2026-12-28, found in the test23 logs; the fix is NOT yet run on a device, test25):**
  With a DLC installed the game loads the DLC's whole copy of the move database and move records (dlc1:\pac\m3_dlc03.pac,
  misc_dlc03.pac), never the mod's m3.pac / misc.pac ("PRM container ... size 1116928"; the Hardys' is 1120768). The new ids had no rows:
  in the frozen pair the player's copied row (+628..) and +672 were 0, in every clean run they were filled. Fix: k14port --merge also
  merges the mods into each installed DLC's copy (mods_merged/dlcdata/*.bin), game/src/mod_dlc.cpp puts that in place when the game loads
  exactly the data it was made from (size + hash; log "[wwe13-dlc]"; WWE13_MOD_DLC_DATA=0: off). A new id the DLC uses itself is renumbered.
  test24 (mode 4) has no rows for the converted moves' events either ("NOT FOUND"): test25 replaces it.
- **test28 (2026-12-28, Flip 2): fine, but no WWE 2K14 disc image was at hand, so the port of 2K14's own moves is still untested.** Found and fixed for
  test29 (checked on stand-ins only):
  - The move-set editor's preview was an empty ring for the Hardys' grapples: with a DLC the game reads the scripts from menu\mvMot_dlc0N.pac
    (third table after m3 / misc). Merged into dlcdata/mvmot_dlc0N.bin, put in place in sub_828F8BC0 / sub_8227AB40 (mod_dlc.cpp, kind 2).
    That this was the cause is read from the code and the 2026-12-01 finding (no script = empty ring); the log line "preview scripts: the DLC's
    with the mods' moves" proves it.
  - modmerge renumbered a clashing new move only in part: not in ZMOT / ZMBS / CAV (what a match reads), not its preview script, not a pin's
    link to its own motion, and it repacked the full record as BPE instead of ZLIB. The Hardys and a 2K14 port clash in nearly every move.
    Left: a clash in a hundred with no free id (the later mod's move wins), and sound.pac's rows keep the old id (a wrong or no call).
  - 54044 Sunset Flip Pin 1 did not pin: its base is Monkey Flip 3. A pin's PRM sub 0 row ends in state 0x0b with a pin hold as the next motion
    (move ids 1300-1315: count, kick-out 0x100, 0x5500), the victim's own id as its next. matchfix.py gives SvR 7553 the hold 1301 (Sunset Flip
    Powerbomb 1's); also a frame at +36 that lay past a shorter new motion's end (55215: 400 of 65). 55215 and 56114 are pins on bases that are
    none too: their hold is not known yet. NOT tested on a device.
  - 54045 is 54043 again (same motion under a second id, charport made one per superstar): nothing more to test.
  - Run is LT (L2), not RB: device scripts that held RB made walking attacks only.
- **test26 (2026-12-28, Flip 2, WWE13_MOD_NEW_MOVES=1): clean.** 54043 starts with both halves at frame 4 and ends (2 of 2); 42062, 40040, 50065, 50484,
  55041, 50602, 40719 fine; Cena against Triple H (the game's own moves) fine; no freeze, no crash, 60 FPS. "move records" comes when Create a
  Moveset opens, as thought. 54045 and 15 other new moves did not come up. So **mode 1 is the default now** (mod_moves.cpp; 0 = off).
- **WWE 2K14's own moves in the importer (test28, NOT yet run on a real disc or a device).** modmerge.cpp port_k14_moves, called by k14port.cpp:
  the moves the ported superstars' 2K14 movesets name and no WWE '13 superstar does. In WWE '13 anyway: just allowed. Else taken over: motion pair
  (every pac / group / bank its base is in; base = nearest WWE '13 move of its hundred), PRM subs 0 1 4 6 with events and lists, SMB, RTI, move
  record, preview script, moves.txt. Left out: motions larger than a match's buffers, track templates (0x82014470) not proven the same by
  a move both games have, hundreds WWE '13 has no move in. <mod>/moves_report.txt says what happened; any error: port without the moves.
  Checked on a stand-in disc (the Hardys' files as "2K14"): 0 of the game's rows and motions changed, 124 new rows and 222 motions right,
  also merged with the Hardys and a DLC. Missing: commentators' calls for these moves (charport/commentary.py does it for the Hardys).
- The move database is read into a 0x120000-byte buffer (DLC + Hardys: 1139488, so ~250 more moves do not fit). mod_dlc.cpp hands a larger one over
  from memory of ours; without a DLC the merge leaves the game's own database in m3.pac then and puts the merged one in dlcdata/m3.bin.
- Build: with the app's v1.0.x tags fetched, CMake stopped ("floor version is behind tag version"): the SDK took them for its own. Fixed in
  sdk/cmake/rex_version.cmake.
- **"No update notice for v1.0.8" (2026-12-28):** v1.0.4 to v1.0.8 show the banner only on the launcher's PLAY page; the launcher opens on the
  page used last, and "Check for updates now" put its find on the hidden page too (seen by running v1.0.7.2's launcher under Robolectric).
  "Start the game directly" never checked. Now: banner on every page, checks in onCreate / onRestart / the direct start (10 minutes apart), a
  daily job with one notification per release (UpdateJob; Android's permission asked once), the releases page's redirect when the API refuses.
  11 Robolectric tests passed (not in the repo); not yet run on a device. Players on v1.0.8 and older still have the old launcher.
- **Test builds need VERSION=1.0.9-test27 (build_apk.sh)**: under the released version's name they never see that release as an update. The
  manifest keeps the last release's name and code until the next release.
- **test25 (2026-12-28, Flip 2, WWE13_MOD_NEW_MOVES=1): NO FREEZE in 17 minutes.** The missing rows were the cause: 42062 and 54043 play and end.
  Left: 54043's victim began at frame 315 of 58 and was let go at once. Cause: PRM sub 6's records (32 bytes) have five lists in sub 7 (4 bytes:
  code, parameter, u16 frame), of which they hold only the sizes (bytes 4-8); sub_821F86E0 gives them out one after the other. The tools
  copied the 43 new sub 6 records without lists, so 3171 of the game's own 7198 records (id 37450 up, everybody's) read a neighbour's.
  What is in them: sub_82398238 / sub_82398D60 take the start frame from codes 10-17 (40-45: the partner's), code 35 is the length, others are
  windows. sub_821F8D30 (mode 4 in mod_moves.cpp) looks up THIS record, not sub 4's events.
  Fixed (test26, not yet run): modmerge 5 tells such a file by its sizes, reads the old records without the new ones and gives a new move its
  base's lists, frames scaled as its timed events were (start frames alike for both roles); newmoves.py read_lists / write_lists /
  scaled_lists in moves09, taunt09, matchfix, merge_prm. Stand-in check: 0 of the game's and the DLC's records changed, sizes fit.
  "[wwe13-dlc] move records" never came in test25: the move records (MOVS/WAZE) seem to be read only for Create a Moveset (to be seen in test26).
- **Timed events in the mods' m3.pac were wrong (never seen: the DLC's copy hid the file).** sub_821F86E0 takes an event start of 0 as "where the
  record before ended", so the events must lie in record order without gaps. newmoves.py / moves09.py / taunt09.py / modmerge added them at the
  end of the hundred: 5102 of 12934 records in the Hardys' m3.pac read the wrong events, for everybody's moves from id 37420 up (without a DLC).
  Now: newmoves.lay_events (used by the tools; matchfix.py repairs old files), modmerge's prm_store; the launcher's merge repairs a single
  mod's m3.pac too. Also in modmerge: move records were cut 24 bytes off (kWazeHead 336, as in newmoves.py), named ones go among the named
  ones, full category lists get their new length, free ids also avoid ids that only the database has.
  Checked against stand-ins made from the Hardys' own files (no DLC file here): all rows, events and records right, by the game's own rules.
- Select screen, test23: leaving the Divas list is right now. "Divas mode" on the grid (up / down step through the Divas, B leaves) is the
  game's own: A on the Divas box while a player still counts as "has chosen" (session player +80, or session +140) makes sub_827770D0 refuse the
  Divas grid, and sub_82798270 goes to mode 1 instead. Left as it is.
- Threads, Alberto Del Rio: 32-40 FPS while his editor is open, also with the fix off. The game writes 9.9 MB a frame anew (2.1 MB with others),
  "parse + contents" 3.6 ms instead of 1.2; our render thread has time left. The game's own work, only in that menu. Not looked into further.
- Announcer: Roman Reigns has no recorded name in WWE '13 (log "no recorded name fits"): nothing to map him to.
- Select screen, test21: name and picture right after the Divas box and after RT / LT. Left: leaving the Divas list with its "Superstar" box puts
  the cursor on a cell without a move (Natalya '14 under CM Punk's name). roster_mods.cpp WatchCells looks such a cell up (test22, not yet seen).
- Select header stuck on "AJ LEE '14" after the Divas box: sub_82794F90 gives 5 (the cell's superstar is not in the cursor's list) and the caller
  shows the entry last found. roster_mods.cpp now takes the cell's superstar itself then, and logs each move ("[wwe13-select]"). If the log shows
  mode 1-3 there, the cursor is still in a list box (see test17's note on the Divas list) and it is another case. Not yet seen.
- test19 / the new v1.0.8 on the Flip 2 (2026-12-27): 20 of 20 starts fine, no heap message; match with entrances 58-62 FPS. The test18 crash
  log has two threads in the heap set-up within the same millisecond. The grey rectangle in the Rumble / Elimination Chamber pictures is the
  blank back of a sign a front-row fan holds up: not a fault of ours as far as the pictures show.
- test19 changes: heap_diag.cpp CheckHeap and the free check walked / repaired the free list without the heap's
  lock (28-byte critical sections at 0x835B4780); a block half freed by another thread looked broken and the "repair" broke the heap
  (test18 with shine B: "heap 0 free list broken", SIGSEGV 3 s after the start). Now under the lock. PC stress test with the generated
  allocator, 3 threads, 3 x 5 s each: before 3 of 3 hung with that message, after 2.2 million operations clean. The one boot in three
  that hung on the loading screen (test17) may be the same; not shown.
- test18 on the Flip 2 (2026-12-27): first LT / RT press works, LAYLA '14 shown, 30-man Rumble 10 min at 58-62 FPS, no crash in it; shine A
  (0.3 / 0.35) looks right and is installed there, B is flatter. v1.0.8: all pages, no mods, match / Backstage Brawl / match fine.
  Open: a grey rectangle bottom right in the Rumble's intro; the select header keeps the old name after a page switch until the cursor
  moves. v1.0.8 empties mods/enabled.txt on Play (on purpose); a mods build writes it again from its own settings on Play.
- test18 changes: (1) the first LT / RT press: SDL takes an axis' first value for its rest position and sends no
  event, so a trigger pulled before any stick movement was lost once; sdl_input_driver.cpp GetDeviceState asks SDL for the triggers
  until the first trigger event (Android only). (2) A 2K14 superstar with the name of one of the game's own is shown with '14 (Layla
  228 / 80; roster_mods.cpp EnsureShownName; roster.txt's name stays for the announcer). (3) Divas list: the select cursor has modes
  (sub_82794F90: at +36292: 0 = the grid, 1-3 = a list that Up/Down scrolls while the box stays): read as the game's own way, nothing changed;
  to be compared with mods off.
- k14rdr's renderer_scene/front_end.cpp does NOT draw wrestlers here: this port replays the game's own draws (renderer_adapter). No
  "[scene]" line is ever logged. A change to how wrestlers look belongs in the game's data, the shaders or the adapter.
- test17 on the Flip 2 (2026-12-26): 60 FPS, no crash, save unchanged. The green A in "HOLD A STAND UP" was a test15 picture. Open: STAND UP and
  the grapple struggle were not reached; one boot of three hung on the loading screen for 2 min (60 FPS, no error; fine after a restart); a
  flat grey rectangle bottom left in an Extreme Rules match (q026-q030, no picture here yet); the first LT / RT on the select screen is
  lost; Up/Down scrolls the Divas list while the box stays on row 3 (B fixes it).
- test12 feedback (owner, Flip 2): moves look and connect much better (converted moves swapped). Open: frame drops in entrances, odd
  artifacts (no picture yet), entrance music very quiet (everyone's, see next point), the "mash A" prompt still shows the Xbox A:
  its texture is not in ps_prompts_small_data.h; dump with WWE13_DDS_DUMP=<dir> + WWE13_DDS_DUMP_MAX=256, then make_ps_prompts_small.py.
- Entrance music volume (read from the code, nothing changed or measured yet): the options menu has Music / SFX / Voice / Cinematics, 0-10,
  default 10 each (settings bytes +59 / +61 / +63 / +64). They reach Wwise only as four RTPCs of 0-100 (sub_829E1260 -> sub_8318CEC0:
  1 music, 0 SFX, 2 voice, 3 cinematics). The per-category table at 0x833D0B00 (MUSIC_ENTRANCE ...) is all 1.0 and ends in a stub
  (sub_82A031E8 -> sub_82726A80), so entrance music has no level of its own to raise. The stereo fold (audio/downmix.h) lowers everything
  by 4.6 dB alike and drops the LFE channel; SetOutputGain is never called. Way to louder music: SFX / voice down at sub_8318CEC0 plus
  SetOutputGain up. Done
  2026-12-26: launcher GAME -> Entrance music (WWE13_MUSIC_BOOST 1 / 2, game/src/entrance_volume.cpp) does that between sub_82AA65B0
  (an entrance scene starts) and sub_82AA6650 (match / menu). NOT tested on a device: the RTPC's curve is in the game's sound banks,
  so 80 / 60 % may be too much or too little. Log: "[wwe13-music]".
- Vintage look: the launcher switch exists since v1.0.8's first build and reaches both the binder and the scene draw (checked in the
  code 2026-12-26: --wwe2k14_film_grain -> ApplyStartSettings -> g_quality.film_grain). Not looked at on a device.
- Converted SvR moves (moves09.py) freeze both wrestlers in matches (Gordbuster 2 on 1 Dec; after a running move on 26 Dec, while
  crowd and commentary go on: they stand in the idle acts 2005x / 2015x). roster_mods.cpp now puts each one's base WWE '13 move in the
  moveset (WWE13_MOD_NEW_MOVES=1: the converted ones); the cause in the converted data is still open. "[wwe13-slots]" lists each
  wrestler's last 8 acts. NOT tested yet; if it still freezes, a WWE '13 move or its loading is at fault.
- test8, both mods on: a 30-man Rumble stood still with one wrestler in the ring for 8 min, no next entrant (OPEN; no
  "[wwe13-script]" lines, so not the new script hooks answering). It stopped after superstar 130 (Ric Flair Retro, 2K14 mod) was
  loaded without errors. "[wwe13-slots]" (every 10 s with mods on) now logs each wrestler's act, frame, place and target. heap_diag.cpp now logs "[wwe13-stuck]" for a load that keeps failing.
  Owner: with mods on the moves look weird or stand still. Not seen with Austin vs The Rock in 4 mod setups; mod wrestlers' own
  moves not checked yet (OPEN).
- What stays in heap 11 is Havok's memory pool (sub_82EDCBB0 / sub_82EDB4D0): +2.6 MB after a Backstage Brawl, then +292 and
  +98 KB. It keeps its high-water mark; not treated as a leak. If it ever fills up, Heap11Fallback takes over.
- Heap 11: our GrowHeaps took 3 MB of the game's 8 MB (for heap 43). Backstage Brawl and the next match filled the 5 MB left;
  Havok's file loader (sub_83094140) wrote through null. Heap 11 is whole again (heap 54 gives the 3 MB) and Heap11Fallback
  (heap_diag.cpp) takes a block from heap 54 when heap 11 is full ("heap 11 full" in the log). Whether something also leaks in
  heap 11 is open: compare its free KB in the "after relayout" lists from match to match. ("failed in heap" lines are
  logged once per size and session, so their count always grows.)
- Ring mat shadows with 3+ wrestlers: left out by the game itself (sub_8273E320: < 3 wrestlers). Option gpu_multi_shadows
  (ring_shadows.cpp, off by default), log "[wwe13-shadows]".
- edram_tiles never existed as a setting: the 1080p code that set it is removed (the error line was harmless).

## NOTES 2026-12-24 (cloud session; branch claude/admiring-hamilton-rq52au; nothing released, nothing tested on a device yet)

1. Xbox 360 creations and saves: the importer is in every build (not only EXTRAS); SAVES has "Import an Xbox 360 save…" (.dat).
   Empty CAW / arena names crashed the game (header display name ""): the SDK's content_manager.cpp and the launcher core
   (creations.cpp) now fall back to the file name. Host test: game/launcher2/core/tests/creations_test.cpp TestEmptyDisplayName.
2. Touch DRAG button (holds LT; issue 17) and a "Depth of field" switch (issue 3): game/src/dof_option.cpp, cvar
   gpu_depth_of_field (hooks sub_82B073C0; 2K14's renderer reads the same cvar). "Vintage look" switch (K14 builds) passes
   --wwe2k14_film_grain=false. The dead "wwe13_dof_composite_nop" set in scene_resolution.cpp (no such cvar ever) was removed.
3. 2K14 addresses still in k14rdr: the port often replaced one address per line. 2K14 data words past 0x836C0000 land in the
   recompiler's function table in WWE '13 (garbage reads). Fixed, each line tagged "WWE '13: k14:X -> Y (why)":
   - checked in WWE '13 code: camera product 0x835AEB60 / camera table 0x835AEBE0 / collapse 0x835AEBF0 (sub_82A973C0 / F0 / 74B0);
     vis words 0x83408E24 / E5C (sub_82508B50); titan 0x835AE6F0, stride 60, slot +28, non-movie +56, controller records
     1792 + 28 slot (state +4, movie +24), 5 slots (sub_8273BDD0, sub_82725DF0, sub_82726370); the circle ground height rewritten
     from WWE '13's own sub_82757678 / sub_825088D0 / sub_825239D0 (char +96 / +104, match table stride 36, other gate).
   - rest_map "sure" words: cam_gate, quads2d, scene_start_wait, crowd_latch_reader, crowd_mgr kMgrGlobal, inputs_core, particle,
     span_timer, walk_single. 0x8376AAF0 -> 0x83485760 (the word before a sure pair; its offsets are unchecked).
   - NOT ported (set to 0 so reads fail cleanly): weapon_rows kMgr / kHolder / kGmList / kBloodPool, crowd_mgr kRingIndex /
     kSinTable, inputs kTaskOwnerGlobal, crowd_latch kTexMgr / kHandleTable, texture_registry, car_paint; the frame-rate read
     0x8392DC58 dropped (30 used). owner_timing kSceneTimingScaleAddr stays (only read with an off-by-default option).
   - Second pass (same day): the rest. audit_unported.py now reports 0. 284 function / call-site constants ported from the maps
     (origin_table.h, surface_role_table.h, shadows, copy alias, crowd, plane / prelight passes...), each tagged "WWE '13: k14 X->Y".
     Checked against WWE '13 itself (its decoded image, the title update applied, local only; and the generated code):
     the particle functions (order + size; the map's "shared" entries were wrong) and their item vtables 0x82054428 / 48 / 08;
     skin data vtable 0x820681A8 + getter 0x82765078; crowd floor / single vtables 0x8202CD04 / 0x8202CD18; the crowd texture key
     [0x8347C628] and handle table [0x835B2EF8] (sub_8222BEC8 = k14 sub_82294F20); crowd ring index 0x83477FA4; sine table
     0x835B5198; screen-test floats by value (120, -120, 80, +-0.9, -1); the floor op-14 / op-15 returns; the billboard-cycle word
     0x8338AA50 and its rule (WWE '13 treats phase 4 like phase 1). The op-19 site table is rebuilt from WWE '13's 24 callers.
   - Kept INACTIVE on purpose: 2K14's own 2D / menu drawing (quads2d / ui / movie sites = 0xFFFFFFFF, their twins noted). WWE '13's
     2D objects are laid out differently (sprite texture handle at +320, 2K14 +400), so the game keeps drawing menus until that
     layout is ported. WWE '13 has no twin of 2K14's glyph / gradation / gradient-sprite leaves or its attire compositor.
   - Not found (never match, 0xFFFFFFFF): texture wrapper vtables, the Threads editor callbacks, the walk range table, the CAW
     portrait untile LR, the page-clock update fn.
     (2026-12-28: WWE '13's Threads callback is sub_830F0038, with another layout: model +304 callback, +308 argument, +588 switch, +376
     the recolour effects; editor +20 == 4, 12 colours from +76 (R, G, B bytes) to c16.., masks 1-3 at slots 7 / 4 / 14. change_colour.h
     stays inactive: nothing in this port calls NoteDrawAsked; wrestlers are drawn from the game's own draws by the reader. The attire
     compositor also exists, CEditExSSCompositTexture::Create = sub_8315B9D8: "no twin" above is wrong for it, not ported.)
   - **Invisible wrestler in Superstar Threads (GitHub issue 24, 2026-12-28).** With the switch on, the game draws the body with the
     effects of edit.pac EDIT/STS. Their pixel programs were in no table, and a draw without a known program is left out: nobody there.
     Now w13_shader_match.h (shader_match.py's rule in C++) gives a wrestler pixel program no table knows the closest 2K14 variant, once,
     when the reader first meets it; slot 2 (2K14's Mask4) stays empty on change-colour programs. This also covers any other skin / attire
     not seen before. Off: wwe13_k14_shader_match=false. Log: "[rdr][w13-alias] pixel program <hash> is in no table: drawn with ...".
     Checked on a PC with the 136 pixel programs of a phone's shader cache (tools/k14port/shader_match_check.cpp: 26 of 26 wrestler
     programs right, no other program taken) and with made-up Threads programs (288 of 288). CONFIRMED on the Flip 2 in test23
     (2026-12-28): Alberto, Big Show and Alicia Fox visible, 10 of 10 colour changes right, invisible again with the switch off. Its six
     programs are alias rows now. NOT in the published v1.0.8. If a vertex program is missing too, the "missing a shader" line names it: dump and alias it.
     A51C5F21635B6A12 (gear, cube specular, no shadow map) was missing as well: alias row added.

## STATUS AT THE END OF 2026-11-30 (read this first; details in the dated notes further down)

Branch `k14-build` on the owner's PC (`D:\Ports Work\WWE 13\wwe13-recomp-android`), all local commits, NOTHING pushed or released.
Build: WSL clone `~/wwe13` (see "Getting this branch" + the WSL notes); `K14=1` for build_apk.sh. Latest APK = Downloads\wwe13-k14-reader.apk.

Done (all checked on the Retroid Flip 2):
1. 60 fps: Xenia's XMP poll sleeps (sdk xmp_app.cpp) made every frame sleep; now only on a real tight loop.
2. 2K14's renderer ("owner mode"): movies, ImGui overlay (FPS counter, dialogs), menus -> match, 60 fps; launcher switch
   "2K14 renderer (beta)" (Graphics, K14 builds, off by default); alias table built in; 2K14's switch table refreshed every frame and
   34 missing speed switches defined (fog entrance 42-58 -> 59-61); draw origins recorded; ~20 wrestlers / 6 arenas / Divas checked.
3. PlayStation icons everywhere incl. the in-match prompts (reversal R2, Y, B, LB textures).
4. 480p / 576p zoomed menus fixed (menus keep 720p; reduced-scene 2D remapped through the SDK's new wwe13_ui_c0_remap).
5. Save loop: not reproducible any more ("Yes" creates the save). The Flip 2 now has its own test save.
6. 2K14 renderer: the Undertaker's cloth coat (shoulders / back were missing) fixed: the reader never heard of CPU-rewritten vertex
   buffers; 2K14's vertex / index buffer unlock report ported (`game/k14rdr/src/vb_unlock_report_w13.h`).

Open (in priority order):
- **Our own renderer in the Undertaker's foggy entrance: 9-20 fps on the Flip 2** (GPU-bound overdraw; probably long-standing, never
  measured before). The 2K14 renderer does the same entrance at ~60.
- The last unaliased program 9926BF42E48EFDBB (an HSL 2D sprite, mostly Capitol Punishment): aliasing it cost late frames, left out.
- `WWE13_UNLOCK_ALL=1` showed locked cells as offered but still LOCKED before the Flip 2 had a save: recheck with the save.
- Not tested on the AYN Odin 2 Portal (b92036fb; the owner's real saves are there: never modify them).
- Next release (v1.0.7 by the tags so far, or "v1.7" if the owner prefers): not started (ask the owner first; GitHub token only in the owner's secret store; the release APK bundles the
  owner's Turnip driver zip; keep game/k14rdr/LICENSE-wwe2k14-recomp and credit Jarrod).
- Requests from players (2026-11-30): a save file that "doesn't work with the recomp" (Google Drive link from the owner: download only
  with the owner's OK); the Hardys (not in WWE '13: see the note below).

**Update 2026-11-29 (Claude Code cloud session):** step 4.1 (texture registry) is ported in commit `bdb8f9d` on top of
`1dff6d6`, NOT built for Android or run yet (see 4.1). On the owner's PC the repo is now cloned at
`D:\Ports Work\WWE 13\wwe13-recomp-android`, branch `k14-texreg` = bdb8f9d (symlinks OK). The cloud session could not
reach the PC (Remote Control lists the folder but does not offer it to cloud sessions), so the build and device test
are open. The owner's shell is Windows PowerShell 5.1: no `&&`, give one command per block.

**Update 2026-11-29, later (Claude Code cloud session 2):** step 1 DONE: the APK builds with both switches (commit
`d108cfd`); the six texture hooks link as mapped. Step 4.2 cause found and tooling added (`e86f2e5`, see 4.2). Not run on a
device yet. How it was built (Linux; on the PC this needs WSL, which is not set up there yet):
- `tools/fetch_thirdparty.sh` (now also fetches volk). Host codegen tool: `cmake --preset linux-amd64
  -DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20` in `sdk/` (clang 18 + libstdc++ 13 lacks `std::expected`),
  `cmake --build --preset linux-amd64-release --target rexglue`, then link `sdk/out/linux-amd64/rexglue -> Release/rexglue`
  (the game build reruns codegen from that path); `cc -shared -fPIC -o game/tools/hostfix/libxstub.so game/tools/hostfix/xstub.c`.
- Codegen: `game/game/default.xex` = the disc's 21,708,800-byte one (`E:\...\WWE13-Android\default.xex`; the 15 MB one in
  `D:\Games\wwe decomp` does NOT take the TU), `game/game/default.xexp` = `E:\...\WWE13-Android\tu_x\default.xexp`; run
  `game/tools/host_rexglue.sh codegen wwe13_manifest.toml` in `game/` (not wwe13_config.toml). Log: "XEX patch applied ... 0.0.1.2".
- Android: NDK r27c, SDK platform 35 / build-tools 35.0.0. `cmake -S game -B out/android -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_TOOLCHAIN_FILE=android/android-arm64-j.cmake -DREXSDK_DIR=sdk -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DWWE13_K14RDR=ON -DWWE13_K14_READER=ON` (ANDROID_NDK, ANDROID_NDK_HOST=linux-x86_64 set); `ninja -C out/android`.
  PIC is required (the SDK sets it only for its own targets). Launcher: same toolchain on `android/launcher-native` into
  `android/launcher-native/build`, after writing `android/launcher-native/gen/launcher_version.h` (from
  `game/launcher2/launcher_version.h.in`, version 1.0.6). APK: `ANDROID_SDK=... EXTRA_LIBS="sdk/out/android-arm64-v8a/librexruntime.so
  sdk/out/android-arm64-v8a/librexgpu-xenos.so" android/apk/build_apk.sh out/android/libmain.so <out.apk>`.
- **Signing key:** `android/apk/debug.keystore` (gitignored), alias `wwe13`, password `android`, SHA-256
  `EA:39:33:35:58:F9:64:E8:...:F9:EF`. Owner's copy: `E:\...\wwe13_tl\mvx\debug.keystore`. Without it the build script makes a
  new key and the APK cannot update the installed game (uninstalling would delete its data, saves included). Never commit it.
- The release bundled a Turnip driver (`ASSETS=<dir>` with `drivers/libvulkan_freedreno.so`); this test build has none (fine on
  the Flip 2, which defaults to the phone's driver).
- Next: install on the Flip 2, demo run with the 3.5 options plus `--wwe13_k14_shader_dump_dir=/sdcard/WWE13/w13_shaders`,
  compare the census lines (4.1), run `tools/k14port/shader_match.py` on the dumps (4.2), then step 3 (needs the local data tar).

**Update 2026-11-29, evening (Claude Code on the owner's PC):** built in WSL and tested on the Flip 2; step 4.2 DONE for the demo.
- **PC build (WSL Ubuntu-24.04, clone `~/wwe13`; no sudo there, so no apt):** the UFC3 setup installed Java 17, SDK platform 35,
  build-tools 35 in `~/Android/Sdk`; NDK r27c (27.2.12479018) added with sdkmanager (the toolchain file needs NDK 27's clang 18 headers;
  NDK 28 is clang 19). Differences from the recipe above: delete the game's `v1.*` tags in the build clone (the SDK's rex_version
  refuses "floor 0.10 behind tag 1.0"); host rexglue with `-DREXGLUE_HOST_TOOLS_ONLY=ON -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined`
  (no X11/Wayland dev libs; libxstub.so covers the 3 xcb calls at run time); pass the toolchain file and REXSDK_DIR as absolute paths;
  EXTRA_LIBS must be `sdk/out/android-arm64-v8a/*.so` (the host build also makes a linux-amd64 librexruntime.so); build_apk.sh calls
  `llvm-strip-18`: symlink it to the NDK's llvm-strip. Windows has no python: run the tools/k14port scripts in WSL.
- **Results (demo match, frame 5400):** run 1 without aliases: 580k draws, 449k bound, 132k missing; only 3 programs missing (2 VS + 1 PS;
  more skin PS in other demos). Wrestlers now draw textured (4.1's texture registry), skin missing. `texture_unregistered_at_use` never
  shows; `slot_without_object` always equals `slot_invalid_type_read_as_texture` (18,600 a 600-frame window): the nulled-stage reads the
  reader handles from the slot's words, not a registry gap. With `tools/k14port/w13_shader_alias.tsv`: **missing a shader 0** of 589k;
  skin, crowd and referee draw (the walls behind the crowd still dark). No crash in any run.
- **shader_match.py fixed:** registry long ranges (indexed arrays) now match an offset read inside them, and decoded registers no
  variant lists (c253-c255 literals) are learned from the known dumps and ignored; samplers scored by overlap. Self-check 84% -> 90%.
- **Speed:** the headless mirror costs ~15 fps. SurfaceFlinger present intervals in the match: mirror on ~25 fps (gaps 16-67 ms, the
  owner sees choppy slow motion), mirror off 32-47 (~41). The launcher's FPS counter (`WWE13_SHOW_FPS`, `mods_hint.cpp`) counts game
  frames, not presents: it said ~40 with the mirror on. Measure with `dumpsys SurfaceFlinger --latency '<SurfaceView ... (BLAST) layer>'`.
- **Smoothness (mirror off, "60 FPS everywhere"):** the Flip 2 makes 42-48 game frames a second, ~49 of 50 late (`[wwe13-flip]`), and
  in a 4-man tag only ~22 reached the screen (every second frame dropped by the paint mailbox: 2K14's Session 95 finding). 2K14's
  present stack, which WWE '13 applies only in its unused owned mode (`src/k14/d3d_owned.h`), fixes that as plain options:
  `--present_keep_paint_pipeline=true --present_guest_frames_once=true --present_ui_idle_wait=true --present_every_frame=true`:
  same tag demo 22 -> 38 fps on screen, steady (max gap 50 ms); menus and match pictures unchanged (checked one option at a time).
  Android default since 2026-11-29 (`game/src/native_settings.cpp`, only where left at default; the Flip 2's own options file is
  empty again): 1-on-1 demo 49 game frames, 48.5-49.8 on screen (max gap 25 ms; was 36-46). Left: ~42-49 frames on a 60 target
  judder and run at ~70% speed; "Lock matches to 30" (game's own 30 mode) should give steady full-speed 30 but latches only at the
  first entrance, and the Flip 2 cannot reach a match: no save there and the "no storage device" dialogs loop (open item below).
  Test tools: inject buttons with `sendevent /dev/input/event9` (the built-in pad; `input keyevent` does not reach SDL).
- **Zoomed menus after a match = the launcher's 480p / 576p "Resolution" (WWE13_INTERNAL_RES):** after the first match the title,
  loading screens and menus draw x2.0 / x1.5 zoomed from the top-left (2D laid out for the 640x480 scene). `scene_resolution.cpp`
  sets `wwe13_ui_c0_remap` to correct that, but no SDK code reads that cvar (never did in this repo, not even v1.0.0): the remap was
  lost from the PC project's SDK. On the Flip 2, 480 buys nothing (CPU-bound: 1-on-1 demo 48.5-49.8 fps at 480, 47.7-48.1 at 720),
  so the owner's Flip 2 is now on "720p (original)". To fix 480/576 for everyone: implement the remap (UI VS c0 == 2/640, 2/480 ->
  1/640, 1/360; the 2D VS hashes include 2AD35AE2F91E8376 / D7B13A1DE5C5BE76, several constant upload paths in the Vulkan command
  processor) or drop those choices on CPU-bound devices.
- **What limits the Flip 2 (demo, `WWE13_FRAME_STATS=1`):** the GPU. `[wwe13-stats]` gpu_busy ~26.5 ms a frame in a tag match
  (~37 fps), the command thread waits ~16 ms a frame for it; no CPU thread is saturated (`top -H`: "GPU Commands" 42%, game
  threads 31/19/15%). 480 vs 720 changes nothing, so the cost is per pass / draw (~11 passes a frame), not pixels. Turnip v27.0.0-R3:
  ~23.8 ms (+~10%), no fault in a 3-minute demo. **2K14's renderer (the step-5 mirror, all shaders aliased) draws the same match in
  ~4 ms GPU a frame** (`[rdr][gpu]` median 4.25 ms; its picture is 640x480 and the walls are still dark): the owner mode (next step 4)
  is the real route to 60 fps. Until then the game runs below 60 and therefore in slow motion (1/60 s of game time a frame).
- **FPS counter fixed** (`game/src/mods_hint.cpp`): counts the frames that reached the screen (`rex::perf::frame_events::presents`),
  not the game's flips. Checked: counter 40, SurfaceFlinger 39.9-40.5.
- **Fresh-install save loop (Flip 2 has no save):** title: enumerate saves (type 1, device 0) -> 0 -> "There is no WWE '13 save ...
  create one?" YES -> `XamShowDeviceSelectorUI(0, 1, 0x100, ...)` (SDK stub answers device 1) -> one `XamContentCreateEx`
  'SaveDrive' / 'SaveData.dat' flags 0x13 (OPEN_EXISTING), synchronous -> X_ERROR_PATH_NOT_FOUND (3) -> "You have not selected a
  storage device ... continue?" and the two dialogs loop; no CREATE call ever comes. The game's routine `sub_8281B0B8`
  (wwe13_recomp.106.cpp) maps result 3 to state 6 (when the caller's param word 0 is non-zero) or 12, stored at +80; other errors
  6 / 10; 0 opens the file (sub_82B759B0). 10 callers of sub_8281B0B8. Next: find what reads state +80 (which value leads to the
  "not selected" dialog vs create), compare with real XAM's answer for a missing save on a selected device (and the selector's
  content_flags 0x100). Run with `--log_level=debug` (the `[content]` lines), inject buttons via `sendevent /dev/input/event9`.
  Workaround meanwhile: put a save on the device (launcher SAVES import / backup restore).
- **Owner mode WIRED (step 4 of next steps, first picture):** `--wwe2k14_rdr_owner=true` (reader builds) now makes 2K14's renderer
  draw AND present: `wwe13_app.h` OnPreSetup (present_detached, capture + live on) and OnPostSetup (g_owner_window + Android window
  source, `k14rdr/src/android_surface_events.h` copied unchanged, gpu_no_draw). 2K14's shipping (stream) build presents through the
  same live reader WWE '13 already runs, so renderer_host/ is not needed. Flip 2 demo, with `--wwe13_k14_shader_alias=<tools/k14port/
  w13_shader_alias.tsv on the device>`: title 60 fps; match **51-55 fps** shown (our renderer 37-48), its GPU ~10.9 ms a frame;
  0 draws missing a shader; wrestlers, crowd, arena, referee, HUD ("DEMO", "Press START") all drawn; no crash in 6 runs.
  Fixed on the way: two more skins aliased (60A560EF9F2E67A7, C8CC36833B9D2E9F); the HUD was off the screen in matches because the
  aliased yRect reads 2K14's fUseProjMatrix / matProj (c28-c32), which WWE '13's quads never set (left over from the 3D scene): alias
  rows take `zero=28-32` (w13_shader_alias.h), fed as literal 0 by reader.h PushBanks. Still open in owner mode: movies black (plane
  flush 0x827FB540 unmapped), no ImGui overlays (FPS counter, dialogs: overlay_drawer.h ~180 lines from 2K14), menus past the title
  untested (save loop), owner_timing still the 8-line stub (2K14's is ~1,500 lines), and frame time beyond the GPU (51-55, not 60).
  New skins in other matches: dump (`--wwe13_k14_shader_dump_dir`), run shader_match.py, add rows. Not the default: the owner's
  Flip 2 plays with our renderer (empty options).
- **Owner mode toward 60 (cheap levers, all measured on the Flip 2 demo, 2026-11-29):** no thread is saturated (`top -H`: the game's
  render XThread ~61%, rdr_render ~35-46%, two game threads 27-31%); flips 50-59 a second, nearly all a little late. The reader costs
  ~7 ms a frame ON THE GAME'S RENDER THREAD (`[rdr][time]`: texture slots 1.6, geometry 0.8-1.0, banks 0.8, shaders / state 0.6 each).
  2K14's bundle 3 (src/bundle3.h, its 45 non-`nf_` levers as launch options): 53-55 fps (+1-2), reader 6.9 ms. SDK pace gate
  (`--gpu_d3d_sync_direct --gpu_d3d_sync_events --gpu_d3d_pace_gate`): handshake waits 0 but no gain. Android performance hint (2K14's
  android_perf_hint.h, now fed once per flip from present_interval.cpp, 2K14 defaults: hint on, big cores off): the Flip 2's Android
  refuses createSession (4 tries, then off); `--wwe2k14_android_big_cores=true` moved 1 thread, within noise. Left for 60: cut the
  reader's render-thread cost (or move it to workers), port 2K14's owner_timing (~1,500 lines), and the "ours" scene pieces (S101
  promotions list in 2K14's wwe2k14_app.h: their own scene drawing, needs WWE '13 struct offsets checked one by one).
- **Profile (simpleperf works: the APK is debuggable; `run-as com.toni.wwe13 simpleperf record -p <pid> --call-graph fp`):** the
  Flip 2's kernel has NO cheap clock: clock_gettime is a real system call (166 ns, MONOTONIC and MONOTONIC_RAW alike) and reads of
  cntvct_el0 trap (132 ns; test program in the session notes). 2K14's reader timed every draw with steady_clock (ReaderTicks off x64):
  ~30% of the game's render thread in a match. Now `--wwe13_k14_reader_times` (default off on Android, on elsewhere; on with the fine
  timers) makes ReaderTicks read no clock ([rdr][time] / census times read 0 on phones). The game's render thread went from 61-69% to
  <=31% of a core; owner mode 52-55 fps (no thread above ~46%). The SDK host clock now uses CLOCK_MONOTONIC on Android
  (clock_posix.cpp; RAW had no gain on this kernel but none is lost). What paces at ~55 now is not CPU: the old SDK command processor
  still answers the game's fences and flips in owner mode -> next: port 2K14's owner_timing (+ owner_no_ring, guest_gpu_only).
- **owner_timing PORTED (2026-11-29 late):** 2K14's owner_timing.h / _core / _det / owner_boot_submit.h / owner_hires_wait.h copied
  unchanged into k14rdr/src, addresses by apply_map.py (16 refs, 0 unmapped; kSceneTimingScaleAddr 0x8392E974 is 2K14 data, unmapped,
  read only with scene_timing_fixed_ms / our vblank, both off); k14rdr/src/d3d_noring.h forwards to src/k14/d3d_noring.h; load_turbo.h
  is a stub (its in-game window flag stays false); src/k14/owner_timing.h includes the port in reader builds. The 7 cvars are defined
  in d3d_layer_glue.cpp, ALL OFF by default (2K14 ships owner_timing + owner_no_ring on). Flip 2 demo, owner mode + bundle 3:
  `--wwe2k14_owner_timing=true` answers every fence / interrupt / flip on our thread (0 left to the original, 0 waits for a dispatch);
  `+ --wwe2k14_owner_no_ring=true` skips every ring submit; picture clean, no crash; but 52-54 fps either way (no gain). Not wired:
  guest_gpu_only / vblank_ours (need the app's OnPreSetup block, 2K14 wwe2k14_app.h ~364-397) and the boot submit.
  Ruled out as the 60 fps limit: GPU (~11 ms), CPU saturation (no thread above ~50%), clock calls, the old processor, the flip
  handshake, core placement. Next: a Perfetto system trace (sched + thread states) over a few match frames to find where the game's
  threads wait inside a frame (the critical path).
- **60 FPS FOUND (2026-11-29 night):** `simpleperf record --trace-offcpu --call-graph fp` (off-CPU stacks) put the game thread's
  waits in `XmpApp::DispatchMessageSync`: Xenia's poll throttles in sdk/src/kernel/xam/apps/xmp_app.cpp (XMPGetStatus sleeps 1 ms,
  XMPGetPlaybackController 10 ms, on any non-main thread) ran on WWE '13's once-a-frame music query, so EVERY frame slept. Now they
  sleep only when the same thread repeats the query within 2 ms (a real tight loop). Owner mode on the Flip 2 demo: **60.0 fps shown,
  60-61 flips, 0 late** (was 52-55). With it the old processor spun a whole core ("GPU Commands" 96%); with
  `--wwe2k14_owner_timing=true --wwe2k14_owner_no_ring=true` it idles: 60 fps, busiest thread rdr_render ~61%, clean picture, no crash.
  Best owner-mode launch options today: `--wwe2k14_rdr_owner=true --wwe13_k14_shader_alias=<device path of w13_shader_alias.tsv>
  --wwe2k14_owner_timing=true --wwe2k14_owner_no_ring=true` + 2K14's bundle 3 (45 non-nf levers). Our own renderer stays ~42 in the
  same demo (GPU-bound). Before owner mode can be the default: movies (black), ImGui overlays (FPS counter, dialogs), menus past the
  title (blocked by the save loop), more skin aliases as other wrestlers appear.
- **Owner mode: movies, overlay, menus DONE (2026-11-30):**
  - Movies: 2K14's movie-plane flush 0x827FB540 IS WWE '13's `sub_8274C250` (addr_map.tsv said "exact"; the same loop, checked in
    the generated code). `k14rdr/src/d3d_textures.h` hooks it (`WWE13_K14_PLANE_FLUSH` now 1; the three 2K14-only taps it fed stay
    out, `WWE13_K14_PLANE_TAPS` 0). The reader reads a movie plane only after this flush names it, hence the black movies. Boot
    logos, the attract video and the arena / entrance video screens now play.
  - Overlay: 2K14's `renderer_adapter/overlay_drawer.h` + `renderer_host/overlay_drawer_core.h` copied unchanged;
    `wwe13_app.h` OnCreateImmediateDrawer / OnPostSetup -> `d3d_layer_glue.cpp` CreateK14OverlayDrawer / InstallK14OverlayPaint
    (paint on the UI thread once per game present, skipped while no dialog is open). The FPS counter and dialogs show.
  - Menus: on a device without a save answer the title's "create a save?" NO, then "start without a storage device?" YES: main
    menu -> Play -> One on One -> Normal -> CM Punk vs Mankind (Smackdown) -> entrance -> match, all drawn right at 60 fps, 0 late
    flips, no crash (Flip 2, best options above). Script: scratchpad `to_match.sh` (sendevent buttons).
  - 4 more skin / gear aliases (non-cube `yCh_skin_shadow_*`, `yCh_gear_shadow_blood_blood_bump`) + 2 trial 2D vertex rows
    (D4DE, 9894: c0/c1/c255 quads like 2AD3 / D7B1, `zero=28-32`; the entrance's venue plate looks right) in w13_shader_alias.tsv.
    Missing then: 3 programs, ~3 draws a frame (FF007B986B7804A6 VS, 044215409CCCBFC8 PS, 9926BF42E48EFDBB PS).
  - Still before a default: the alias table is a file pushed to /sdcard (it should ship in the APK or be built in); every new
    wrestler / arena may bring unaliased skins (then that body is invisible, where our renderer draws it); the bundle-3 options
    and owner_timing / no_ring would need to become owner mode's defaults.
- **Launcher switch (2026-11-30, the owner: "if the performance wouldn't break for better chips, gladly"):** Graphics ->
  "2K14 renderer (beta)" checkbox, off by default, shown only when `build_apk.sh K14=1` (Features.K14; the reader APK). It writes
  `WWE13_RENDERER_2K14=1` to env.txt; the game (`d3d_layer_glue.cpp` ApplyK14RendererChoice, first in OnPreSetup) then sets
  `wwe2k14_rdr_owner` plus owner_timing, owner_no_ring and the 8 bundle-3 switches this build has (each only if left at default).
  **37 of 2K14's 45 bundle-3 switches do not exist in this port** (their code was not copied; as launch options they were silently
  unknown), so the 60 fps never depended on them. The alias table is now built in: CMakeLists.txt turns
  tools/k14port/w13_shader_alias.tsv into `k14gen/w13_shader_alias_builtin.inc` (a raw string), used when
  `--wwe13_k14_shader_alias` is empty ("-" = none). Checked on the Flip 2 through the launcher itself: switch on -> "10 of 10
  owner options applied", "14 aliases read from the built-in table", demo and CM Punk vs Mankind from the menus at 60 fps, 0 late;
  switch off -> no owner mode, our renderer as before (~40 fps). NOT checked on a faster chip (the Odin 2 Portal was not
  connected): run the same there before calling it safe for every device.

## Getting this branch

The owner's PC folder `E:\ROMs\microsoft_xbox360_w\microsoft_xbox360_w\wwe13_tl\mvx\` has:
- `wwe13-k14-renderer-port.bundle` (git bundle, branch `k14-renderer-port` on top of v1.0.6 7e1b7a3):
  `git clone https://github.com/dzepdzep/wwe13-recomp-android && cd wwe13-recomp-android && git fetch <path>/wwe13-k14-renderer-port.bundle k14-renderer-port:k14-renderer-port && git checkout k14-renderer-port`
  (on Windows enable symlinks: `git config core.symlinks true` before checkout, Developer Mode on; 6 symlinks in `game/k14rdr`).
- `wwe13-k14port-local-data.tar.gz` (LOCAL ONLY, never commit): the decrypted game images (`xex/w13.bin` base,
  `xex/w13tu.bin` title-update, `xex/k14.bin` 2K14), the instruction listings `idx_w13.pkl` / `idx_k14.pkl` and caches
  the `tools/k14port` scripts read. Unpack into a folder and point the scripts' `T=` / path constants at it.
- `HANDOFF.md` (this file).

## 0. Rules from the owner (Toni): read first

- **Never modify the user's real saves.** Odin save md5 25341f3e15c89b2e0baf2082079fce1b; backup on the PC at
  `wwe13_tl\mvx\save_bak_1125_SaveData.Dat`. Don't push anything to `/sdcard/Download` that combines with save paths.
- Use only the owner's own game discs / DLC. **No generated code, game images or game-derived binaries in the repo**
  (the `*.bin` images and `idx_*.pkl` listings stay local).
- Keep replies short, with numbered options to pick: the owner finds typing long text hard.
- Test on the devices yourself (adb). The owner watches usage: don't run long blind loops.
- If a "Shell isn't allowed" / install-unknown-apps dialog shows on a device: Cancel. Do not change that security setting.
  Change device system settings only with permission.
- The GitHub token lives only in the owner's secret store; never commit or print it. Ask before pushing or releasing.
- Don't download / install third-party GPU driver binaries yourself; only push zips the owner supplies.
- Mesa: its AGENTS.md says AI must not contribute to Mesa GitLab. Patch Mesa locally only; never push Mesa or
  Jarrodfeng's repos.
- Give credit: 2K14's code is Jarrod's (BSD 3-Clause). Any release that ships it must keep
  `game/k14rdr/LICENSE-wwe2k14-recomp` and credit Jarrod (github.com/Jarrodfeng/wwe2k14-recomp).

## 1. Layout and build

- `sdk/`: our ReXGlue SDK fork. `game/`: the WWE '13 game project. `android/`: APK build scripts and the Java launcher.
  `tools/fetch_thirdparty.sh` fills `sdk/thirdparty`. Build steps: README.md "Building from source" (clang 18-20, CMake,
  Ninja, Java 17, Android SDK 35, NDK r27; codegen runs on the owner's own `default.xex` + `default.xexp`).
- APK: `ANDROID_SDK=… EXTRA_LIBS="librexruntime.so librexgpu-xenos.so" android/apk/build_apk.sh libmain.so out.apk`.
  The manifest is versionCode 8 / versionName 1.0.6.
- **This branch's switches (both default OFF; without them the game builds exactly as v1.0.6):**
  - `-DWWE13_K14RDR=ON` builds `k14rdr` (2K14 renderer core + effect SPIR-V) and `k14live` (97 .cpp: adapter, scene,
    game, host, scene_live, assets, case + scene/post SPIR-V). 0 errors on Android.
  - `-DWWE13_K14_READER=ON` (needs the first) defines `WWE13_K14_READER=1` for the game, links both libs, adds
    `src/k14_cvars.cpp`, `k14rdr/src/dev_build.cpp`, `k14rdr/src/start_settings.cpp`. The APK grows to ~166 MB.
- Long builds: run ninja in the background with a log; a fresh k14live build takes ~5 minutes.

## 2. Devices (adb)

- Retroid Pocket Flip 2 `2037b27d` (Snapdragon 865, Adreno 650), AYN Odin 2 Portal `b92036fb` (not plugged in at
  handoff), Retroid Pocket Classic (parrot). Also a Google TV Streamer and a GT78 on the same adb: leave them alone.
- Install: copy the APK to `/sdcard/Download`, open it with Chrome
  (`am start -a android.intent.action.VIEW -d file:///sdcard/Download/X.apk -t application/vnd.android.package-archive -n com.android.chrome/com.google.android.apps.chrome.Main`),
  tap the file, then Update. Flip 2 taps: (630,580) then (1432,684). Odin: (525,480) then (1432,688).
- Launcher: `am start -n com.toni.wwe13/.LauncherActivity`. On the Flip 2 the real screen is 1920x1080:
  PLAY nav (160,348), PLAY button (1230,150), GRAPHICS nav (200,452), driver row (1420,414).
  The Flip 2 is set to "Phone's own driver" (the default on Adreno 6xx).
- Benchmark: the title screen's attract DEMO match starts ~85 s after launch. Logs: `logcat | grep wwe2k14`;
  `[wwe13-stats]`, crashes show as "gave -4" / FATAL; `[d3d][noring] consumer after N presents` = frames alive.
- **Option files live in the app's external files dir**, `/sdcard/Android/data/com.toni.wwe13/files/`:
  `launch_options_user.txt` (ONE `--flag=value` per line, read after launch_options.txt), `env_user.txt` (KEY=VALUE).
  Write them with `echo` (toybox `printf --` drops text). The owner's own files are empty / `WWE13_SHOW_FPS=1`:
  put them back after tests.

## 3. What was done (this session series)

1. **Address map 2K14 -> WWE '13** (`tools/k14port`, notes in the project doc). WWE '13's generated code is the
   **title-update** build: use `tools/xex/xexp_apply.py` (needs `liblzx.so` built from `xlzx_lib.c` + libmspack lzxd)
   to make the TU image from the owner's `default.xex` + `default.xexp`. Results: `addr_map_v4.tsv` (the renderer's
   247 addresses: 212 sure, 10 shared, 6 likely, 19 absent = 2K14-only), `rest_map_v2.tsv` (1058 more),
   `offsets_map.tsv` (struct offsets: e.g. the skinned model is 16 bytes smaller, the crowd manager 156 bytes larger).
   The tools hard-code `/home/claude/...` paths and need the local `idx_w13.pkl` / `idx_k14.pkl` listings (built by
   `lst2.py` from each game's generated `*_recomp.*.cpp`); fix the paths before rerunning.
2. **SDK**: ours already had 2K14's SDK chain up to their patch 117; this branch adds 118 (mnk bare modifiers) and
   119 (Android SDL poll sentinel off). Tested on the Flip 2.
3. **2K14's renderer copied in**: `game/k14rdr/src` = their files under their original paths (diffable against
   upstream tag android-v0.4.4), plus `README.md`. `game/k14rdr/thirdparty/rexglue-sdk-src` is a symlink to `sdk/`
   (their includes reach stb / xxHash through it).
4. **The adapter reader plugged into our D3D layer** (2K14's D3D layer was already ported in `game/src/k14`):
   - `game/src/k14/renderer_adapter/reader.h` and `frame_stats.h` forward to the k14rdr copies when
     `WWE13_K14_READER`, else the old stubs. `k14rdr/src/{d3d_inline_types,d3d_owned,d3d_shader_bind,guest_gpu_only,guest_view}.h`
     are symlinks to our `src/k14` versions (one copy, WWE '13 addresses). `half2_hooks.h` includes k14rdr's
     `thumb_defer.h` under the flag.
   - Addresses in the copied code were rewritten by `tools/k14port/apply_map.py` (code only, never comments or
     strings; each changed line keeps a `k14:` note). **Never run it twice over the same file** (a WWE13 address can
     equal another 2K14 key): pass the list of newly copied files. 22 addresses are still unmapped (weapons, circles,
     stage slots, casters): `apply_map_report.tsv`.
   - cvars: `tools/k14port/cvar_gen.py` writes `game/src/k14_cvars.cpp` from 2K14's cvar shards for every
     `FLAGS_*_storage_` the link reports undefined (loop: link, generate, link).
5. **First device run (Flip 2):** with `--wwe2k14_rdr_capture=true`, `--wwe2k14_rdr_live=true`,
   `--wwe2k14_rdr_live_png_every=600`, `--wwe2k14_rdr_capture_dir=/sdcard/WWE13/k14cap` (saved as
   `/sdcard/WWE13/k14_reader_test_options.txt`) their renderer runs as a **headless mirror** next to ours; the game
   plays normally (~42 fps). Demo match: 5400 frames drawn, 605k draws, 459k bound, 147k "missing a shader".
   `live_5473.png` shows the ring, ropes, turnbuckles, steps, apron and shadows correctly; wrestlers, crowd and
   background are black, no HUD.

## 4. Next steps (in order)

1. **Texture registry** (2026-11-29, Claude Code: PORTED, NOT YET BUILT ON ANDROID OR RUN): `k14rdr/src/d3d_textures.h` = 2K14's
   file, addresses via `apply_map.py` (D3D library rows added to `extra.tsv`); `src/k14/d3d_textures.h` forwards to it under
   `WWE13_K14_READER` (stub otherwise); its two cvars are defined in `d3d_layer_glue.cpp`. Hooks: create 82B902E0, destroy
   82B95280, lock 82B8F9D8, unlock flush 82B8E700, unmap 82ABE540, D3DX load 82BB4A50. The movie-plane flush (2K14 0x827FB540)
   is unmapped: its hook is behind `WWE13_K14_PLANE_FLUSH` (0). Checked only by a host `clang -fsyntax-only` with a stand-in
   pch. To do: build with both switches (a link error on a hook = that address is not a function in our codegen), run the demo,
   compare the census lines below; find 0x827FB540's WWE '13 address. Original note: our `game/src/k14/d3d_textures.h` was a 7-line stub; port 2K14's `src/d3d_textures.h`
   (D3D library addresses: 2K14's minus 0x1184E0 inside 0x82CA3000-0x82CD2000; data via `tools/k14port/port.py` /
   `dmap.py`). The census lines `slot_without_object`, `slot_invalid_type_read_as_texture`,
   `texture_unregistered_at_use` should drop.
2. **Missing shaders** (wrestlers, crowd). Cause (2026-11-29, Claude Code, code reading): the binder finds a draw's
   programs by the XXH3 of the guest microcode (`binder.h` FindVariant -> `fx_registry.h` kHashes, made from 2K14's
   shaders; reader.h `original_hash` / PixelShaderInfo `hash`). The ring / background / shadow programs are the same bytes
   in both games; WWE '13's `yCh_*` (wrestlers) and `yAudience*` / `yAudDefault*` (crowd) are not, so they miss.
   Added (NOT BUILT OR RUN YET; host syntax check of the new headers only):
   - census line `[rdr][live] missing programs N (M PS); most draws: <hash> VS|PS <draws> ...` every 600 frames.
   - `--wwe13_k14_shader_dump_dir=<dir>`: each guest program written once as `<hash>.vs/.ps` (game data: local only).
   - `tools/k14port/shader_match.py <dir>`: decodes each dump (float constants read, vfetch count, tfetch slots), scores
     it against every 2K14 variant's constants / attributes / samplers, prints a self-check on the dumps kHashes already
     knows, writes `shader_alias.tsv` (weak or tied rows commented out).
   - `--wwe13_k14_shader_alias=<tsv>`: FindVariant falls back to it for hashes kHashes lacks.
   Run: dump during the demo, pull the folder, run the script, check its "check:" percentage, push the tsv, rerun with
   the alias option, compare "missing a shader" and the live PNG. (2026-11-29 evening: DONE for the demo, see the update at the top;
   other wrestlers / arenas will bring new skin programs: dump, rerun the script, add its rows to `w13_shader_alias.tsv`.) If an aliased program's math differs from 2K14's
   (same constants, other code), the picture is wrong though bound: then that effect needs its own SPIR-V.
3. Fix `viewport_z_inverted` if it matters (WWE '13 may set depth differently).
4. **Owner mode** (`--wwe2k14_rdr_owner`: their renderer presents, the SDK's presentation detached). Not wired in
   WWE '13 yet; read 2K14's `wwe2k14_app.h` / `owner_timing.h` / `renderer_host`.
5. Then the "ours" pieces one by one (UI/2D first), checking each piece's struct offsets from `offsets_map.tsv` on the
   device (some low-vote rows are wrong, e.g. liquid_hook kMapChar 48->496).
6. Flip 2 / Adreno 6xx: the goal of all this is a stable 30 fps there.

## 5. Other open items (not this branch)

- Fresh-install "no storage device" save bug.
- Turnip on Adreno 6xx: GPU page fault (kgsl EPROTO) after ~4800-7800 presents; push-constant picture fix is in
  v1.0.6 (TU_DEBUG=push_consts_per_stage). Local Mesa 26.3.1 build with env-gated debug patches (crumbs etc.);
  notes in the project doc `own-turnip-build-2026-11-25.md`.
- Optional: "Import 360 save" in the launcher; small Android tweaks from 2K14 (perf hints, setFrameRate, thermal).

## 6. Where the notes are

The owner's claude.ai project "wwe 13 port revolution an dorid" holds the detailed docs, especially
`claude/k14-renderer-port-plan-2026-11-26.md` (full step 1-3 details), `claude/k14-android-v044-comparison-2026-11-26.md`,
`claude/turnip-*`, `claude/release-v106-2026-11-25.md`.
- **More matches with the 2K14 renderer (2026-11-30, launch option owner mode, built-in table):** Rey Mysterio vs Stone Cold
  (WWE.com arena) and two tag matches (Justin Gabriel & John Cena vs Epico & The Great Khali at Capitol Punishment; Gabriel & Cena vs
  Stone Cold & Randy Orton at SummerSlam): 60 fps, 0 late flips, no crash. Two more skins were missing (Cena's neck and forearms):
  83CC22623D7D0095 / DC82CAC8C2CBDD23 = the non-cube `yCh_skin_flex_muscle_shadow_bss_*` (shader_match 0.967), added to the table.
  After that only 9926BF42E48EFDBB PS stays missing (an arena effect, ~0.3 draws a frame; the tool scores it 0.37, left out).
  Driving the menus by sendevent: the game drops a button pressed within ~1-2 s of the previous screen change; on the character
  screen the first page picks controller sides (d-pad there moves the controller off 1P: B and A again resets it).
- **PlayStation icons checked everywhere (2026-11-30):** title dialogs, main menu, character select (L1/R1, PS controller
  pictures, Share), match setup (L2/R2), loading tips (R1), pause menu, control settings, the tutorial (L2, L / R sticks, Square,
  Circle), with both renderers. One gap found and fixed: the in-match prompts that are textures of their own (not cells of the
  icon sheets): the reversal prompt over a wrestler's head (64x64, "RT") and four 64x32 icons (Y, B, LB x2). New
  `game/tools/ps_prompts/make_ps_prompts_small.py` (plain Python) resamples OUR existing PS artwork from ps_prompts_data.h onto
  each icon's spot -> `src/ps_prompts_small_data.h`; ps_prompts.cpp applies both tables. Seen on the device: the reversal prompt
  now shows R2. Finding textures: `WWE13_DDS_DUMP=<dir>` (env) + a DXT decoder (the session used a C# one through PowerShell;
  WSL here has no PIL / numpy, and pip would mean a download).
- **More 2K14-renderer matches:** The Rock '98 vs Undertaker (Extreme Rules arena): 4 more aliases (gear blood, two cloth ties
  resolved to the opaque variants, and the Undertaker entrance's soft-particle fog, 9 M draws in the run). With the fog drawn the
  entrance runs 42-58 fps on the Flip 2 (the match 60, 0 late). Divas cannot face men in a Normal match; not tried yet.
- **2K14's switch table was dead in WWE '13 (found 2026-11-30, fixed):** the Undertaker entrance's fog (3,300 soft-particle draws a
  frame) ran 42-58 fps: CPU-bound (rdr_render 100%: Adreno driver 30%, memcpy 26%, kernel 20%; the game's render thread ~100%, half of
  it the reader's per-draw capture), GPU only ~14 ms. Cause: 2K14 reads most renderer switches by NAME through rdr_switches.h,
  refreshed once per guest frame from frame_stats.h FrameStats::OnSwap, which WWE '13 never calls (it has its own VdSwap hook): every
  table switch read 0 (not even its default), and 34 of the bundle-3 cvars were not even defined (nothing links against them).
  Fix: `src/k14_cvars_switches.cpp` (the 34 definitions copied from 2K14 v0.4.4 cvars), `rdr_sw::RefreshFromCvars` in
  d3d_layer_glue.cpp VdSwapOverride, and the 34 bundle-3 values applied with owner mode (`--wwe13_k14_speed_switches=false` leaves
  them at 2K14's defaults for an A/B). Result on the Flip 2: the fog entrance 59-61 fps (a few late frames at camera cuts), rdr_render
  40-55%; the demo match 60, 0 late; picture checked (entrances, fog, crowd, HUD, menus). Still not wired from FrameStats::OnSwap:
  scene_frame::SnapshotMode, skips_auto::AtGuestFrame (scene / D3 paths, off in WWE '13). Draw origins are also not recorded in the
  port (every draw "untagged"), so the switches that key on origins (particles_ours, D3 markers) still see nothing.
- **Save loop: gone (2026-11-30).** On the current build a device without a save answers the title's "create a save?" YES with the
  normal notice ("Custom Superstar data is dependent of the saved game data"), then creates it (`[content] create ... flags 814:
  result 0, disposition 1`, then `flags 812`), and boots straight into the main menu afterwards (Creations enabled). No code change
  was needed (an SDK change of the OPEN_EXISTING error was tried and reverted: the game reached the create path with the stock 3).
  The Flip 2 now has its own test save (userdata/B13EBABEBABEBABE/545108B4/00000001/SaveData.dat); the owner's real saves are on the Odin.
  `WWE13_UNLOCK_ALL=1` showed the locked cells as "offered" but still LOCKED on the Flip 2 before it had a save: recheck with a save.
- **480p / 576p zoom: fixed (2026-11-30).** Two parts: (1) `scene_resolution.cpp` leaves the menus' own scene-size request (the
  return to the front end, lr 0x826C7D2C) at 720p; only the match load (lr 0x82737E54) gets 640x480 / 1024x576. (2) The 2D drawn while
  the scene is reduced (loading screens, the match HUD): the SDK now defines `wwe13_ui_c0_remap` (vulkan/command_processor.cpp; it was
  set by the game but never existed) and in IssueDraw rewrites a UI vertex shader's c0.xy (2/w, 2/h -> 1/640, 1/360, the four VS hashes
  from scene_resolution.cpp) in the register file, marking the vertex constants dirty; the game sets the cvar again in OnPostSetup
  (the GPU plugin is loaded after OnPreSetup). Checked on the Flip 2 with our renderer: 480 and 576, loading card, demo HUD and title
  after the demo all at normal size. With the 2K14 renderer, 480 shows the 640x480 scene as 4:3 with its 2D right (no remap needed there).
- **Draw origins recorded (2026-11-30):** `game/k14rdr/src/draw_origin_w13.h` = the core of 2K14's draw_origin.h: tags on the three
  recorders (op 15 sub_82AA0B28 through crowd_options.cpp's existing hook, op 19 sub_82B03F20, op 68 sub_82ABDE60; each one's opcode
  checked in the generated code) and the three replay handlers (82AA3AA0 / 82B03EC8 / 82AA3DF8); `wwe2k14_draw_origin` defined (true).
  Not ported: the model-part / 2D / post-effect scopes, origin_table.h's classes (its call sites are 2K14's: every draw is "tagged but
  unclassified"). Census: untagged 0 (was every draw), 23 origins; demo 60 fps, 0 late. Particle sites mapped (particle_runs.h /
  particle_lite.h: the three particle functions 82925C08 / 829265F0 / 82926F00, laid out exactly like 2K14's; recorder calls at
  0x82926580 / 0x82926E60 / 0x82927854) and WWE '13's soft pixel program accepted. `--wwe2k14_rdr_particles_ours=true` then folds the
  Undertaker fog (8.6 M draws into 397 k merged), picture right, but no measurable fps gain over the switch table fix (the game's own
  particle code is the cost): left off, as in 2K14.
- Test-tool note: earlier sessions' `nohup adb logcat` captures were never stopped (64 found and stopped); a capture file's tail is
  still the newest run's.
- **The last missing program (9926BF42E48EFDBB, 2026-11-30): left unaliased on purpose.** A 2D sprite's HSL shift (c2 + constants at
  c244-c255), nearest 2K14 variant ySprite_hsl_fragment. Aliased, the Capitol Punishment arena (where it mostly draws) ran ~3.5 late
  frames a second on the Flip 2; without it 0, and no screenshot showed it missing. If wanted later: find what it samples (probably a
  scene copy) before aliasing. Test-tool note: with a save on the device the title flow is Start, the Attention notice, A, the menu;
  the scripted arena / Play presses sometimes drop a press (check a screenshot before measuring).
- **Undertaker coat in the 2K14 renderer (2026-11-30): fixed.** Sleeves drew, the cloth parts (shoulders, back, lapels) did not.
  Not a shader (all bound; the _trans_ cloth variants changed nothing). `--wwe2k14_rdr_page_watch=true` showed the coat whole: the
  reader kept its first copy of buffers the CPU rewrites, because in WWE '13 nothing ever reported a CPU write to it (2K14 reports
  file reads, its native memcpys / crowd skinning and the game's vertex-buffer unlock; none were ported). Ported the unlock report:
  `game/k14rdr/src/vb_unlock_report_w13.h` (VB unlock sub_82B94970 = k14 sub_82CACE50, IB unlock sub_82B94A30 = k14 sub_82CACF10).
  Census: ~62 unlocks a frame, ~620 KB, the biggest 48 KB (lr 0x82B0F9E4). Flip 2: coat whole (tkV_n13), match 60 fps with 0 late;
  the fog entrance 58.8 fps mean (60.0 before, when those buffers were never re-read). Page watch itself costs far more (not used).
  Still not reported to the reader: file reads into reused memory, LZX decompression; if something else ever shows stale, port
  2K14's file_trace.h / lzx_probe.h reports the same way.
- **Our renderer: the Undertaker's fog entrance runs 9-20 fps on the Flip 2** (GPU-bound overdraw); the 2K14 renderer ~60.
- **The Hardys (asked by players, 2026-11-30): not in WWE '13 or 2K14.** The owner wants them as ready-made mods (players should not
  need the other game). Existing pieces: the mod overlay folders + `game/src/roster_mods.cpp` (new ids in free slots, a record copied
  from an existing wrestler: moveset, name, music, titantron, entrance) and `game/tools/k14port` (2K14 wrestler -> WWE '13 mod folder,
  same Xbox 360 formats; designed to run on each player's own 2K14 disc). Games with the Hardys on the owner's PC: WWE 2K18 / 2K19 /
  2K20 PC (`D:\Games`, new-gen x64 formats, a different skeleton, far more polygons), SvR 2007 / SvR 2011 Xbox 360 (`D:\Games\svr2007`,
  `D:\Games\wwe decomp`; old formats and animation system), SvR 2006-2011 PS2 (RetroBat; low detail). Using the game's own animations
  on a model rigged to WWE '13's skeleton is what keeps the moves glitch-free. Ready-made packs contain the other game's art: keep them
  out of the repo and APK (rule in section 0); distributing them is the owner's call. Not started. Feasibility and design (no other
  game is recompiled; Xbox 360-era sources first, the owner's 360 images in `F:\ROMs\microsoft_xbox360_w\microsoft_xbox360_w`; base port first): `docs/CHARACTER_MODS.md`.
