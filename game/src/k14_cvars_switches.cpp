// WWE '13 port: 2K14's renderer switches that its code reads BY NAME (renderer_adapter/rdr_switches.h, refreshed once per guest
// frame), so the link never asked for them and they were missing. Definitions copied unchanged from 2K14 android-v0.4.4
// src/cvars/cvars_*.cpp (Jarrod, BSD 3-Clause: game/k14rdr/LICENSE-wwe2k14-recomp). All default as in 2K14.
#include "../k14rdr/src/keep_stream.h"
#include "../k14rdr/src/cvars/cvar_defaults.h"
#include <cstdint>
#include <rex/cvar.h>

REXCVAR_DEFINE_BOOL(wwe2k14_rdr_lazy_banks, false, "wwe2k14",
                    "S102 T1: the render thread resolves a draw's shader constants (bank defs + patches) only when it packs them, into pooled memory reused frame to frame, "
                    "instead of expanding every bank of every frame at parse time (up to ~18 MB a frame); false = the old expansion. Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_handoff_memory, false, "wwe2k14",
                    "S102 T8: the reader hands each live frame to the render thread as its tables (frame_handoff.h), no serialise on the swap thread and no parse on the render thread; "
                    "false = the frame's bytes as before. The case ring and a capture still serialise. Read every frame, at record time");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_members_instanced, false, "wwe2k14",
                    "S102 T6: the crowd's members (with --wwe2k14_rdr_crowd_ours) are one instanced draw per group of members that share their material and constants (the world rows per instance) instead of one draw each; "
                    "false = one draw per member. Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_lasting_draw, false, "wwe2k14",
                    "S102 T3 (a): a frame the sink would skip, whose lasting bind keeps more than wwe2k14_rdr_lasting_draw_pct percent of its draws, is drawn and shown "
                    "instead (lasting_draw.h); the 30 fps rate skip is never overridden. Read every frame");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_alias_fullsize, 0, "wwe2k14",
                     "Session 102 lane G8 (docs/renderer/ALIAS_FULLSIZE.md, src/renderer_adapter/copy_alias.h): read EVERY frame, 0-3. Drops the full-size (screen-sized, 1280x720-class) resolve copies the strict alias "
                     "rule keeps; the readers sample the source target for the rest of the frame. 1 (safest): only a copy that a later whole copy into the same destination follows. 2: also the last copy "
                     "into a destination, and depth copies. 3: also a destination only the Present reads (needs a live run with violations 0 first). It takes its copies WHATEVER --wwe2k14_rdr_copy_alias "
                     "(any mode, census 1 included) and --wwe2k14_rdr_copy_alias_classes say, scene colour and other classes included; it refuses a destination the CPU ever read back and counts every read-back "
                     "of one it aliased ([rdr][copy_alias] full-size line). Needs the new renderer (owner mode); not with DLSS");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_crowd_ids_once, false, "wwe2k14",
                    "S102 T11: the crowd contributor (with --wwe2k14_rdr_crowd_ours, or any sink that makes the live record) builds each member's id string once and reuses it, "
                    "interns the ids with no heap string per member, and reuses its member / palette copies across frames; the record's bytes are the same. false = a formatted string and two heap strings per member per frame. Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_origin_memo, false, "wwe2k14",
                    "S102 T11 (R13 cut 5): a one-entry memo of the last draw-origin tag in front of the thread-local map, so the several lookups a draw makes for one replay record cost one map find. "
                    "false = a map find per lookup. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_bank_dirty, false, "wwe2k14",
                    "S102 T12 (R13 cut 4): constant-bank change detection on the render-command thread without the C runtime memcmp: the dirty-block compares are inline SSE2, and an emit builds only blocks that can differ from the last bank sent (not dirty with the same literals = skipped; dirty with no literal = a patch with no compare). Banks are byte-identical to off. false = the old compares. Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_note_memo, false, "wwe2k14",
                    "S102 T14 (R13 per-draw cost): the census add of a note the reader has counted before (a name it writes on many draws, e.g. viewport_z_inverted) goes to cached cells instead of a std::string and two std::map finds; "
                    "the census window and the seen set are the same. false = the map path. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_shader_memo, false, "wwe2k14",
                    "S102 T14 (R13 per-draw cost): a table of the vertex / pixel shaders already resolved, found by object, declaration, strides and microcode address and checked against a kept copy of the whole microcode, "
                    "in front of the microcode hash and the map find the one-entry last-shader memo falls back to; the same shader info comes out. false = hash and find. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_pin_hash, false, "wwe2k14",
                    "S102 T14 (R13 per-draw cost): the thin-draw pin set answers key / triple membership from a hash table built when it is published, not a binary search over a sorted vector; the same answers. "
                    "false = the binary search. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_lasting_nogroup, false, "wwe2k14",
                    "S102 K2 (R16 piece C): a skipped frame's lasting bind keeps only the passes that feed its lasting copies. The model-part group rule (every pass holding an engine-object draw is kept when one is) is gone: the D3 / thin "
                    "call ordinals and the call-count guards are counted over the whole frame's ops, so a dropped object pass shifts nothing (lasting_prune.h, binder.h). false = the group rule (v0.3.2). Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_skip_lean, false, "wwe2k14",
                    "S102 K1 (R16 piece A): the per-frame bookkeeping every handled frame does for the lasting-copy classifier (the state-guard walk of lasting_prune.h) runs on flat arrays instead of hash maps; the same results, "
                    "a smaller cost for a frame that is handled but not drawn. false = the maps (v0.3.2). Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_copy_direct, false, "wwe2k14",  // S102 C5, read every frame
                    "Session 102 lane C5 (docs/renderer/COPIES_LEFT.md section 6, src/renderer_adapter/copy_alias.h): read EVERY frame. A copy the strict alias rule admits (the crowd card bake, small sprite / post stand-ins of at most 128 pixels a side) is REMOVED: its pass renders straight into the copy's destination, so the readers sample the destination itself and no copy, alias or source layout change exists. Needs the destination to be made with target usage (images made while the switch is on). Default off");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_origin_index, false, "wwe2k14",
                    "S102 T14b (R20 brief C): the draw-origin lookup answers by the id the tag carries (a lock-free chunk array the writer fills) instead of the one-entry memo and the thread-local map; the same key comes out. "
                    "false = the memo / map path. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_scene_strings_once, false, "wwe2k14",
                    "S102 T11b (R20 cut 1): the live scene record's repeated strings (the crowd's member ids, the arena's slot ids and names) are made once, in one pool that every frame's table starts as a copy of; "
                    "a contributor writes a pool field with no hashing, no formatting and no heap string. The record names the same strings (Str of every field is equal; field numbers differ; files are written with only the strings used). "
                    "false = every string interned again every frame. Read every frame, at the record's start");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_arena_fragments, 0, "wwe2k14",   // S102 R18-B3, PerFrame
                     "Session 102 lane R18-B3 (docs/renderer/ARENA_FRAGMENTS.md, src/renderer/arena_fragments.h): a bit mask of cuts to the arena's shaded fragments, no look change. 1 = the arena draws proven to have an output alpha of exactly 1 "
                     "are drawn with the alpha blend switched off (it equals the source colour there, and the destination is no longer read). 2 = the prepass also takes the families the census found opaque in effect. 0 = off (the default). Read every frame");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_upd_lean, 0, "wwe2k14",
                     "S102 U2 (R22 cuts 2-6): bit mask of our per-frame work taken off the game's update thread: 1 the host-write page marks (the census-only 'notified' marks, 2 of the 4 fetch_or per word, are made only while a census is on), "
                     "2 the draw-origin writer lookup (a last-key memo and a direct-mapped cache), 16 (S102 U3) model-entry round 2 (guest memory resolved once, the consumer palette written in place, the arena frame buffers swapped), 8 the game-wide op-21 recorder hook goes straight to the original from any other site, 4 the model-entry contributors (the light state compared in place, the arena world's per-frame memo, the wrestlers' unknown-model counters skipped). "
                     "Same reader inputs with it off or on (tools\\upd_lean). 0 = off. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_frame_facts, false, "wwe2k14",   // S102 R21-A, PerFrame
                    "Session 102 lane R21-A (docs/renderer/FRAME_FACTS.md, src/renderer/frame_facts.h): facts our render thread re-derived every frame are derived once: the arena record's object ids classified by a byte test (no std::string / sscanf per object), the blend keys of the 120 Hz tween / DLSS motion path not made while neither is on, the thin draws' key counts in a flat table. The picture is byte-identical.");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_frame_roundtrip, 0, "wwe2k14",   // S102 lane R18-B1, PerFrame (rdr_switches.h)
                     "Session 102 lane R18-B1 (docs/renderer/FRAME_ROUNDTRIP.md, src/renderer_adapter/frame_roundtrip.h), 0-2, read every frame: the frame buffer's round trip. 1: a colour + depth restore whose sources are exactly what its "
                     "targets already hold (a whole copy of the colour target, a depth source equal to the depth target, nothing written to either since, by the frame's own ops) is left out, and so is the self blit (no pass, no copies). "
                     "Exact. 2: also (step 2) the scene target and the frame buffer are one image for the span. Off by default. Not with DLSS or a velocity pass");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_swap_once, 0, "wwe2k14",
                     "S102 SW1 (SWAP_TAIL.md section 5, R20 4b / 5c): bit mask of work the game's swap thread did every frame whose answer does not change, now done once: 1 the live scene record's tables are recycled (cleared, capacity kept: "
                     "no allocation and no fresh pages a frame), 2 the crowd contributor writes a member's id by the pool field it kept (no id cache lookup, no id string touched), 4 the dev overlay's paint request is posted to the UI thread only while a dialog "
                     "is open. The same records (byte-equal) and the same pictures. 0 = off. Read every frame (the record's start / the present)");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_crowd_fast, false, "wwe2k14",  // S102 R21-C, read every frame
                    "Session 102 lane R21-C (docs/renderer/CROWD_RANK_FAST.md, src/renderer_adapter/crowd_rank.h): read EVERY frame. The crowd's rank work done once and flat: whether a program is a crowd one comes from a table made once (not two string compares on each of the frame's ~1,300 draws), and the density rank's memory of positions is an open-addressing table instead of a node map (the same ranks and counters, bit for bit). false = as before. Pictures are byte-equal");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_slot_content_skip, false, "wwe2k14",
                    "S102 T15 (R13 section 7): AddTextureSlot's hit path skips the EnsureContent call when the image was already checked this record frame (the call's own first return, taken before it). false = the call every slot of every draw. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_slot_ways, false, "wwe2k14",
                    "S102 T15: the reader keeps 4 records per texture slot (round-robin) instead of 1, so draws that alternate two textures or two shaders on a slot hit. false = one record per slot. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_sampler_memo, false, "wwe2k14",
                    "S102 T15: the sampler table index of a slot's descriptor inputs is remembered within the frame tables' generation (no descriptor build, hash or map find for a repeat). false = built and deduped at every slot miss. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_geo_hash_once, false, "wwe2k14",
                    "S102 T15: a small vertex stream's full hash is made once per draw (the memo check) and handed to the content key, instead of up to three times. false = hashed again at each use. Read every frame, at the present");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_bank_blocks, false, "wwe2k14",
                    "S102 T1b: constants by block map: each bank def is a 64-entry map (256 B) of 64-byte blocks, and the packers copy the register ranges a variant reads block by block, "
                    "so a bank is never assembled for them (implies lazy banks; whole-bank readers still assemble on first read). false = lazy_banks / the old expansion. Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_frame_direct, false, "wwe2k14",  // S102 C3, read every frame
                    "Session 102 lane C3 (docs/renderer/COPIES_LEFT.md, FRAME_CLASS.md): G8's full-size alias at level 3 (segments, depth, the Present), under its own switch and census line. The frame buffer's resolve copies and the Present's copy are not made; the readers sample the source target. Not with DLSS, a velocity pass or a D3 marker frame. Default off");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_shadow_direct, false, "wwe2k14",  // S102 C3, read every frame
                    "Session 102 lane C3 (docs/renderer/COPIES_LEFT.md, src/renderer_adapter/copy_alias.h): with shadows_ours on, the whole copies of one of our shadow images into another of the same size are not made: the readers sample our map image (a per-segment alias of the texture to the map). With the half-rate shadows (every tier's default) a destination is left alone when a copy into it has a source the half rate skips, and everything is left alone until the shadow maps are learned; also not with a D3 marker frame, a turn or the plane blank skip (all counted). Default off");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_alias_small, 0, "wwe2k14",  // S102 G12, read every frame
                     "Session 102 lane G12 (docs/renderer/COPIES_LEFT.md, src/renderer_adapter/copy_alias.h): read EVERY frame, 0-2. Lifts lane 190's class mask and copy-alias mode for the copies its strict rule already admits: "
                     "1 = classes crowd bake (not while --wwe2k14_rdr_crowd_bake_skip=2), shadow, rim and post (the rim class is unexercised: no capture has a rim copy the rule admits yet) ; 2 = also scene colour and other (held back until `read-backs of aliased destinations (small)` is counted 0 live). The readers sample the source target for the rest of the frame. Default 0 (off)");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_plan_memo, 0, "wwe2k14",
                     "S102 R23-P (docs/renderer/PLAN_MEMO.md, src/renderer_adapter/plan_memo.h): bit mask of the render thread's planner work done every frame whose answer does not change, removed: 1 the post chain read (the pixel shader looked up first "
                     "and cached, the written-by-another-draw mark made once a pass), 2 the copy alias planner's event list (a counting sort by image, the site marks once a pass), "
                     "4 the props' match evidence (the scan stops at the first crowd member or second actor). The same plans, the same pictures. 0 = off. Read every frame (the bind's start)");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_render_lean, 0, "wwe2k14",
                     "S102 RT1 (docs\\renderer\\RENDER_LEAN.md): per-frame work on our render thread whose answer does not change, as a bit mask: 1 = the texture descriptor sets are kept across frames "
                     "(keyed by the views and samplers they name; freed when an image they name is destroyed), 2 = the scene record's arena is found once per record on the hooks side, "
                     "4 = hand-off pieces (a staging buffer pool for UpdateImage, the UI hook's same-record skip, the plane shadow sort only where needed, the lasting-prune Note without per-frame hash nodes). "
                     "0 = today's code. Read every frame");
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_member_cut, false, "wwe2k14",
                    "Session 102 lane T13 (R13 cut 3): never send the crowd members the new renderer draws itself. On: the game does not record the op-15 draw of every stands / floor member except the first of each mesh run "
                    "(the run's anchor carries the class's bank and picture; every op 21 stays), while the binder has proved ours draws the members from the scene record (the gate of member_thin_core.h: 3 clean frames, "
                    "one run in 32 recorded in full as the proof, the stamp proof, a hole unproves it, 3 holes in 10 s latch it off; a class ours cannot draw, a tiled frame, a refused / unpaired frame stay recorded). "
                    "Read once per crowd draw run through the per-frame switch table, so it can be flipped live. Needs --wwe2k14_rdr_crowd_ours (+ --wwe2k14_rdr_crowd_floor for the floor site) and --wwe2k14_scene_records; "
                    "census only with the legacy --wwe2k14_scene_crowd. The old --wwe2k14_rdr_crowd_member_thin=2 still means the same cut. Inert (logged once) without --wwe2k14_rdr_crowd_ours and --wwe2k14_scene_records. Not for a determinism run. Claim (R13 cut 3, counts x 4.5-7 us a recorded draw, NOT measured): the game's render-command thread saves about 0.4-0.65 ms in Bryan's light stretch (92 member draws a thin frame in the capture) and 1.3-2.0 ms in his heavy stretch (about 290 a thin frame in the live log), and our render thread pays +1.1-1.4 ms a drawn frame (BENCHMARKS.md, the run 178 reading). "
                    "Docs: docs/renderer/SKIP_GAME_WORK_MAP.md 20");
REXCVAR_DEFINE_INT32(wwe2k14_rdr_record_skip, 0, "wwe2k14",
                     "Session 102 lane UQ1 (R22 cut 6): do not record what the new renderer never uses, at the source, on the game's update thread. A bit mask (PerFrame, read once per crowd draw run); default 0 = "
                     "byte for byte as before. Bit 1 = the crowd: the op-21 (the card's constants c76-c78) of every far card whose op-15 the card cut drops is not recorded either (the observer that feeds the scene record "
                     "reads the card's world before the recorder would run, so ours gets everything it read before; the first card of each type, a proof run, an unproven frame and a tiled frame record in full). "
                     "Needs --wwe2k14_rdr_card_cut doing its work (inert otherwise, counted as declined). Not for a determinism run. Claim: 0.4-0.55 ms of the update thread in Bryan's entrance (R22 profile share). "
                     "Bits 2 (stands members) and 4 (floor members) = the same for the stands / floor members whose op-15 the MEMBER CUT drops (member_thin_hook.h; need --wwe2k14_rdr_member_cut, inert otherwise). Bit 256 (0x100) = TEST ONLY, THE PICTURE IS WRONG (our renderer draws no crowd): our own observers on the update thread (crowd_live::OnOp21, OnPalettes) return at once and the game still records everything; one Surface flip measures what the observers cost. Bit 128 (0x80) = TEST ONLY, THE PICTURE IS WRONG: no crowd card, stands member or floor member record (op 21 + op 15 at 0x825130AC/C4, 0x82518554/74, 0x8276ED38/60) is made, whatever our renderer needs; it exists so one Surface flip measures the ceiling of removing all crowd recording from the update thread. "
                     "Docs: docs/renderer/RECORD_SKIP.md");
