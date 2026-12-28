// WWE '13: 2K14's D3D layer (Half 2 + layer F1-F3 + no-ring), ported from Jarrodfeng/wwe2k14-recomp (BSD) into src/k14.
// WWE '13 links the same Xbox D3D library: code addresses are 2K14's minus 0x1184E0 (instruction streams compared:
// 0x82CA4000-0x82CD1000 match 90-100%), data addresses mapped from the library's own references (tools13/dmap.py).
// Every switch is 2K14's (wwe2k14_d3d_layer / _copy / _inline / _noring); all default off.
#include "rex_compat.h"
#include <sched.h>
namespace wwe13_perf {
void AddWait(int64_t ns);
void OnSwap();
int AbPhase(const char* what);
}
#include <chrono>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <rex/logging.h>
#include <rex/cvar.h>
#include <rex/perf/timeline.h>
#include <rex/runtime.h>
#include <rex/system/xtypes.h>
#include <rex/kernel/xboxkrnl/video.h>

REXCVAR_DEFINE_BOOL(wwe2k14_rdr_readback_defer, false, "wwe2k14", "(2K14 adapter reader; not in the WWE '13 port)");
#if defined(WWE13_K14_READER) && WWE13_K14_READER
// 2K14's texture registry (k14/d3d_textures.h -> k14rdr/src/d3d_textures.h); their cvars_0.cpp text.
REXCVAR_DEFINE_INT32(wwe2k14_d3d_textures, 0, "wwe2k14",
                     "Session 87 (D3D layer stage 4, textures): 0 = off; 1 = registry + trace logging only; 2 = the cut: texture "
                     "objects registered from the create / destroy hooks, a slot's object id carried to the SDK, whose texture "
                     "cache binds by the object's identity (needs the layer, no-ring level 3 and gpu_d3d_tex_abi)")
    .range(0, 2);
REXCVAR_DEFINE_INT32(wwe2k14_d3d_textures_log_max, 6000, "wwe2k14",
                     "Session 87 (D3D layer stage 4, textures): at most N create / destroy / flush lines in the trace mode (the rest "
                     "are counted in the census)");
// WWE '13 port: the reader's programs 2K14's shader table does not know (k14rdr/src/renderer_adapter/w13_shader_alias.h).
REXCVAR_DEFINE_STRING(wwe13_k14_shader_dump_dir, "", "wwe2k14",
                      "WWE '13 port (dev): a folder; each guest program the adapter reader meets is written there once as <hash>.vs / "
                      "<hash>.ps (game data: keep it local). Empty = off");
REXCVAR_DEFINE_STRING(wwe13_k14_shader_alias, "", "wwe2k14",
                      "WWE '13 port: a TSV of <hash hex><TAB><2K14 variant name> rows (tools/k14port/shader_match.py) for the "
                      "programs 2K14's shader table does not know. Empty = off");
REXCVAR_DEFINE_BOOL(wwe13_k14_shader_match, true, "wwe2k14",
                    "WWE '13 port: a wrestler pixel program that neither 2K14's shader table nor the alias table knows is drawn with the "
                    "closest 2K14 variant (w13_shader_match.h); false: its draws are left out, the wrestler part is invisible");
#if defined(__ANDROID__)
#define WWE13_K14_READER_TIMES_DEFAULT false
#else
#define WWE13_K14_READER_TIMES_DEFAULT true
#endif
// 2K14's owner timing (k14rdr/src/owner_timing.h; their texts). WWE '13: every switch OFF by default (2K14 ships owner_timing and
// owner_no_ring on in owner mode); turned on by launch option while it is being verified on the device.
REXCVAR_DEFINE_BOOL(wwe2k14_owner_timing, false, "wwe2k14",
                    "Session 100 (strip-360 B4/B5): in owner mode the game's fences, interrupts and flips are answered by our own guest thread "
                    "(no packets for the old command processor); false: the old path's packets as before");
REXCVAR_DEFINE_BOOL(wwe2k14_owner_no_ring, false, "wwe2k14",
                    "Session 100 (strip-360 B6): in owner mode (with --wwe2k14_owner_timing) the library's ring submit is skipped: the old command "
                    "processor gets no work and idles; false: segments still submitted (and parsed, drawing nothing)");
REXCVAR_DEFINE_BOOL(wwe2k14_owner_boot_submit_ours, false, "wwe2k14",
                    "Session 101 lane 231 (owner mode with --wwe2k14_owner_no_ring): the boot's one ring submit is answered by us (owner_boot_submit.h)");
REXCVAR_DEFINE_BOOL(wwe2k14_owner_guest_gpu_only, false, "wwe2k14",
                    "Session 101 lane 241: no SDK graphics provider / command processor / presenter (needs owner timing, no_ring, boot_submit_ours). "
                    "Not wired in WWE '13's app yet");
REXCVAR_DEFINE_BOOL(wwe2k14_owner_vblank_ours, false, "wwe2k14",
                    "Session 101 lane 260: the guest vblank from the owner timing thread (needs guest_gpu_only). Not wired in WWE '13's app yet");
REXCVAR_DEFINE_BOOL(wwe2k14_owner_load_batch, false, "wwe2k14",
                    "S102 H2: with our vblank, the load windows' vblank burst is dispatched in batches (WWE '13: no load turbo, stays inert)");
REXCVAR_DEFINE_DOUBLE(wwe2k14_owner_scene_timing_fixed_ms, 0.0, "wwe2k14",
                      "Session 101 lane 260: > 0 reports a fixed scene time. WWE '13: keep 0 (its scale word address is 2K14's, unmapped)");
REXCVAR_DEFINE_BOOL(wwe13_k14_reader_times, WWE13_K14_READER_TIMES_DEFAULT, "wwe2k14",
                    "WWE '13 port: the reader's per-draw timers ([rdr][time] / census statistics). Off on Android: a phone without a cheap "
                    "clock paid a system call per timer (Flip 2: ~30% of the game's render thread in a match)");
#else
REXCVAR_DEFINE_INT32(wwe2k14_d3d_textures, 0, "wwe2k14", "(2K14 stage 4 texture objects; not in the WWE '13 port)");
#endif
REXCVAR_DEFINE_BOOL(wwe2k14_rdr_owner, false, "wwe2k14",
                    "2K14's owner mode (builds with WWE13_K14_READER): their renderer draws and presents, the SDK's presentation detached "
                    "(wwe13_app.h; the app's ImGui dialogs drawn by their renderer). Needs --wwe13_k14_shader_alias for WWE '13's own skins");

#include "k14/half2_hooks.h"
#include "k14/owner_timing.h"
#include "k14/d3d_textures.h"
#if defined(WWE13_K14_READER) && WWE13_K14_READER
#include "../k14rdr/src/renderer_adapter/rdr_switches_cvar.h"  // rdr_sw::RefreshFromCvars (VdSwapOverride)
// 2K14's draw origins (k14rdr/src/draw_origin_w13.h): the recorder / replay hooks; the cvar from 2K14 cvars_5.cpp.
REXCVAR_DEFINE_BOOL(wwe2k14_draw_origin, true, "wwe2k14",
                    "S101: tag every draw record with the code that submitted it (renderer names, docs/renderer/NAMES.md); false = all draws unnamed");
#include "../k14rdr/src/draw_origin_w13.h"
// 2K14's vertex / index buffer unlock report (k14rdr/src/vb_unlock_report_w13.h): CPU-rewritten buffers (the Havok cloth) re-read.
#include "../k14rdr/src/vb_unlock_report_w13.h"
uint64_t wwe13_origin_tag_open(PPCContext& ctx, uint8_t* base, uint32_t op) {
  return wwe2k14::draw_origin_w13::OpenTag(ctx, base, op);
}
void wwe13_origin_tag_close(uint8_t* base, uint64_t token) { wwe2k14::draw_origin_w13::CloseTag(base, token); }
#endif

// VdSwap: the guest frame counter the layer reads, and the no-ring consumer's swap words (2K14 kernel_overrides.h).
namespace rex::kernel::xboxkrnl {
void VdSwap_entry(mapped_void buffer_ptr, mapped_void fetch_ptr, mapped_void unk2, mapped_void unk3,
                  mapped_void unk4, mapped_u32 frontbuffer_ptr, mapped_u32 texture_format_ptr,
                  mapped_u32 color_space_ptr, mapped_u32 width, mapped_u32 height);
}
namespace wwe13 {
inline void VdSwapOverride(mapped_void buffer_ptr, mapped_void fetch_ptr, mapped_void unk2,
                           mapped_void unk3, mapped_void unk4, mapped_u32 frontbuffer_ptr,
                           mapped_u32 texture_format_ptr, mapped_u32 color_space_ptr, mapped_u32 width,
                           mapped_u32 height) {
#if defined(WWE13_K14_READER) && WWE13_K14_READER
  // 2K14's renderer switches (rdr_switches.h) are read from the cvars once per guest frame, before the frame number is published
  // (2K14 frame_stats.h FrameStats::OnSwap). WWE '13 never called it: every table switch read 0, not even its default.
  rdr_sw::RefreshFromCvars(wwe2k14::g_guest_frame.load(std::memory_order_relaxed) + 1);
#endif
  wwe2k14::g_guest_frame.fetch_add(1, std::memory_order_release);
  rex::perf::timeline::Record("vdswap");
  wwe13_perf::OnSwap();
  // WWE13_PIN_RENDER=<cpu list, e.g. 7>: the presenting (render) thread is pinned there once (experiment).
  static thread_local bool pin_done = false;
  if (!pin_done) {
    pin_done = true;
    if (const char* v = std::getenv("WWE13_PIN_RENDER"); v && *v) {
      cpu_set_t set;
      CPU_ZERO(&set);
      for (const char* c = v; *c; ++c) {
        if (*c >= '0' && *c <= '9') CPU_SET(*c - '0', &set);
      }
      const int r = sched_setaffinity(0, sizeof(set), &set);
      REXLOG_INFO("[wwe13-pin] render thread pinned to {} ({})", v, r);
    }
  }
  rex::kernel::xboxkrnl::VdSwap_entry(buffer_ptr, fetch_ptr, unk2, unk3, unk4, frontbuffer_ptr, texture_format_ptr,
                                      color_space_ptr, width, height);
  wwe2k14::d3d_noring::AfterVdSwap(REX_KERNEL_MEMORY()->TranslateVirtual<uint8_t*>(0), buffer_ptr.guest_address());
}
}  // namespace wwe13
REX_HOOK(__imp__VdSwap, wwe13::VdSwapOverride)

// One more frame in flight (WWE13_FRAME_QUEUE=2): the D3D present (sub_82B9B2E0) blocks on the fence it inserted at the
// previous present ([device+15344], BlockOnFence sub_82B9D540 at 0x82B9B9C4), so the game cannot build frame N+1 until
// the command processor has finished frame N. On the 360 the GPU front end is quick; here the command thread needs
// ~10 ms a frame, which serialises with the game's own ~10 ms. With 2 the present waits for the fence of the frame
// before the previous one instead.
REX_EXTERN(__imp__sub_82B9D540);
REX_HOOK_RAW(sub_82B9D540) {
  static const int depth = [] {
    const char* v = std::getenv("WWE13_FRAME_QUEUE");
    return v ? std::atoi(v) : 1;
  }();
  rex::perf::timeline::Scope wwe13_tl_bof("bof_b", "bof_e", uint32_t(ctx.lr), ctx.r4.u32);
  if (depth >= 2 && uint32_t(ctx.lr) == 0x82B9B9C8u) {
    // Wait for the fence of the present (depth - 1) calls back (0 = none yet): depth 2 = as before, the one before the previous.
    static uint32_t ring[8] = {};
    static uint32_t n = 0;
    const uint32_t d = uint32_t(depth > 8 ? 8 : depth);
    const uint32_t previous = ctx.r4.u32;  // the previous present's fence
    ctx.r4.u64 = n >= d - 1 ? ring[(n - (d - 1)) & 7] : 0;
    ring[n & 7] = previous;
    ++n;
  }
  __imp__sub_82B9D540(ctx, base);
}

// The D3D library's wait loops (BlockOnFence, the present's flip wait, ...) call this one iteration body (sub_82B99A70:
// a short delay loop + the GPU-hang checks; r3 != 0 = keep waiting) back to back: the render thread burned ~40% of its
// CPU time spinning here (profile: __imp__sub_82B9D540 24%, __imp__sub_82B99A70 18%) while it waited for the command
// thread. A short sleep per iteration frees the core (less heat, more room for the command thread).
// WWE13_SPIN_SLEEP_US=<us> (default 40; 0 = spin as the original). In-run A/B (WWE13_AB_PERIOD_S): same fps either way
// (58.55 vs 58.47, 58.03 vs 57.94 over ~9500 frames each). (Sleeping in the command thread's WAIT_REG_MEM polls too did
// cost: -0.36 fps, 23% more late frames - those stay yield-spins.)
REX_EXTERN(__imp__sub_82B99A70);
REX_HOOK_RAW(sub_82B99A70) {
  static const int sleep_us = [] {
    const char* v = std::getenv("WWE13_SPIN_SLEEP_US");
    return v ? std::atoi(v) : 40;
  }();
  const auto t0 = std::chrono::steady_clock::now();
  __imp__sub_82B99A70(ctx, base);
  // (with WWE13_AB_PERIOD_S: A = spin, B = sleep WWE13_SPIN_SLEEP_US or 40)
  const int ab = wwe13_perf::AbPhase("spin");
  const int us = ab < 0 ? sleep_us : ab == 1 ? (sleep_us > 0 ? sleep_us : 40) : 0;
  if (us > 0 && ctx.r3.u32 != 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(us));
  }
  wwe13_perf::AddWait(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

// For crowd_options.cpp (the crowd runs are pushed to the SDK's command processor).
void wwe13_crowd_push(const uint32_t* first, const uint32_t* others, uint32_t count) {
  if (auto* cp = wwe2k14::half2::Cp()) {
    if (!cp->scene_crowd_blocked()) cp->SceneCrowdPush(first, others, count, false);
  }
}
bool wwe13_crowd_blocked() {
  auto* cp = wwe2k14::half2::Cp();
  return !cp || cp->scene_crowd_blocked();
}

#if defined(WWE13_K14_READER) && WWE13_K14_READER
// Owner mode's ImGui overlay (2K14 wwe2k14_app.h OnCreateImmediateDrawer / OnPostSetup, stream build): the app's dialogs (the FPS
// counter, the mods hint, prompts) are recorded on the UI thread into an overlay list that 2K14's renderer draws over each picture.
#include "../k14rdr/src/renderer_adapter/overlay_drawer.h"
namespace wwe13 {
std::unique_ptr<rex::ui::ImmediateDrawer> CreateK14OverlayDrawer() {
  auto drawer = std::make_unique<wwe2k14::rdr_overlay::Drawer>(wwe2k14::rdr_reader::g_live);
  wwe2k14::rdr_overlay::g_drawer = drawer.get();
  REXLOG_INFO("[rdr][overlay] the new renderer draws the app's dialogs");
  return drawer;
}
void InstallK14OverlayPaint(std::function<void(std::function<void()>)> post, rex::ui::Window* window, rex::ui::ImGuiDrawer* imgui) {
  if (!imgui || !wwe2k14::rdr_overlay::g_drawer) return;
  // Once per game present: the UI thread paints the dialogs; no request while no dialog is open and nothing is on the screen.
  wwe2k14::rdr_reader::g_on_present = [post = std::move(post), window, imgui] {
    wwe2k14::rdr_overlay::RequestPaint(post, window, imgui, /*skip_idle=*/true);
  };
}
}  // namespace wwe13
#endif

#if defined(WWE13_K14_READER) && WWE13_K14_READER
// The launcher's "2K14 renderer" switch (env WWE13_RENDERER_2K14=1, LauncherActivity.java) turns owner mode on, with the option set measured
// at 60 fps on the Retroid Flip 2 (HANDOFF.md, 2026-11-29 / 30): owner_timing + owner_no_ring (the old command processor idles) and the
// switches of 2K14's "bundle 3" (their speed levers). 34 of those are read by name through the switch table (rdr_switches.h) and were
// undefined here until 2026-11-30 (src/k14_cvars_switches.cpp); --wwe13_k14_speed_switches=false leaves those 34 at 2K14's defaults (A/B).
// Each only if left at default (a launch option still wins). Called first in OnPreSetup.
REXCVAR_DEFINE_BOOL(wwe13_k14_speed_switches, true, "wwe2k14",
                    "WWE '13 port: with the 2K14 renderer, also turn on 2K14's bundle-3 speed switches read through its switch table "
                    "(lazy banks, geometry hash once, sampler / shader memo, ...). false = 2K14's defaults for those (A/B)");
namespace wwe13 {
void ApplyK14RendererChoice() {
  const char* env = std::getenv("WWE13_RENDERER_2K14");
  const bool asked = env && std::strcmp(env, "1") == 0;
  if (asked && rex::cvar::GetFlagSource("wwe2k14_rdr_owner") == rex::cvar::Source::kDefault)
    rex::cvar::SetFlagByName("wwe2k14_rdr_owner", "true");
  if (rex::cvar::GetFlagByName("wwe2k14_rdr_owner") != "true") return;
  struct Kv { const char* k; const char* v; };
  static const Kv kOwner[] = {
      {"wwe2k14_owner_timing", "true"}, {"wwe2k14_owner_no_ring", "true"},
      {"wwe2k14_rdr_card_cut", "true"}, {"wwe2k14_rdr_fb_fast", "true"}, {"wwe2k14_rdr_pack_once", "true"},
      {"wwe2k14_rdr_low_no_fullsize_copies", "true"}, {"wwe2k14_rdr_low_present_noclear", "true"},
      {"wwe2k14_rdr_low_shadow_small", "true"}, {"wwe2k14_rdr_skip_dead_prelight", "true"}, {"wwe2k14_rdr_prelight_compute", "true"},
  };
  static const Kv kSpeed[] = {
      {"wwe2k14_rdr_lazy_banks", "true"},
      {"wwe2k14_rdr_handoff_memory", "true"}, {"wwe2k14_rdr_members_instanced", "true"}, {"wwe2k14_rdr_lasting_draw", "true"}, 
      {"wwe2k14_rdr_alias_fullsize", "1"}, {"wwe2k14_rdr_crowd_ids_once", "true"}, {"wwe2k14_rdr_origin_memo", "true"}, 
      {"wwe2k14_rdr_bank_dirty", "true"}, {"wwe2k14_rdr_note_memo", "true"}, {"wwe2k14_rdr_shader_memo", "true"}, 
      {"wwe2k14_rdr_pin_hash", "true"}, {"wwe2k14_rdr_lasting_nogroup", "true"}, {"wwe2k14_rdr_skip_lean", "true"}, 
      {"wwe2k14_rdr_copy_direct", "true"}, {"wwe2k14_rdr_origin_index", "true"}, {"wwe2k14_rdr_scene_strings_once", "true"}, 
      {"wwe2k14_rdr_arena_fragments", "1"}, {"wwe2k14_rdr_upd_lean", "15"}, {"wwe2k14_rdr_frame_facts", "true"}, 
      {"wwe2k14_rdr_frame_roundtrip", "2"}, {"wwe2k14_rdr_swap_once", "7"}, {"wwe2k14_rdr_crowd_fast", "true"}, 
      {"wwe2k14_rdr_slot_content_skip", "true"}, {"wwe2k14_rdr_slot_ways", "true"}, {"wwe2k14_rdr_sampler_memo", "true"}, 
      {"wwe2k14_rdr_geo_hash_once", "true"}, {"wwe2k14_rdr_bank_blocks", "true"}, {"wwe2k14_rdr_frame_direct", "true"}, 
      {"wwe2k14_rdr_shadow_direct", "true"}, {"wwe2k14_rdr_alias_small", "2"}, {"wwe2k14_rdr_plan_memo", "7"}, 
      {"wwe2k14_rdr_render_lean", "7"}, {"wwe2k14_rdr_member_cut", "true"}, {"wwe2k14_rdr_record_skip", "7"},
  };

  int set = 0, missing = 0, total = 0;
  auto apply = [&](const Kv* list, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      ++total;
      if (rex::cvar::GetFlagSource(list[i].k) != rex::cvar::Source::kDefault) continue;
      if (rex::cvar::SetFlagByName(list[i].k, list[i].v)) {
        ++set;
      } else {
        ++missing;
        REXLOG_WARN("[rdr][owner] owner option {} is not in this build", list[i].k);
      }
    }
  };
  apply(kOwner, std::size(kOwner));
  if (REXCVAR_GET(wwe13_k14_speed_switches)) apply(kSpeed, std::size(kSpeed));
  REXLOG_INFO("[rdr][owner] 2K14 renderer ({}): {} of {} owner options applied, {} unknown", asked ? "launcher" : "launch option", set,
              total, missing);
}
}  // namespace wwe13
#endif
