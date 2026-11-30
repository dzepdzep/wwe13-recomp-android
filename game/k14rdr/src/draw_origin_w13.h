// WWE '13 port: the core of 2K14's draw_origin.h (android-v0.4.4, Jarrod, BSD 3-Clause): every draw record the game writes carries the
// call site of the code that submitted it across the engine's record / replay boundary, so the reader's DrawOrigin is filled (until
// 2026-11-30 every draw was "untagged" in WWE '13, and every switch keyed on an origin - particle runs, the D3 markers - saw nothing).
//
// Recorders (each writes a 32-byte record header into the thread's command list; +12 is free, the replay handlers read +16..+28):
//   op 15 indexed draw     2K14 sub_82BB10C0 = WWE '13 sub_82AA0B28 (already hooked by crowd_options.cpp: it calls Open / Close below)
//   op 19 inline vertices  2K14 sub_82C1B350 = WWE '13 sub_82B03F20
//   op 68 thread callback  2K14 sub_82BCBDD8 = WWE '13 sub_82ABDE60
// Replay handlers (r3 = the record): op 15 82BB41E8 = 82AA3AA0, op 19 82C1B2F8 = 82B03EC8, op 68 82BB4540 = 82AA3DF8.
// (tools/k14port addr_map_final.tsv; each recorder's opcode checked in the generated code: li 15 / 19 / 68, stored at +0.)
// Only the core: no model-part / 2D / post-effect scopes (2K14's PartScope, UiScope, ApplyPostSite), so pass_site / object / part /
// widget stay 0 and op 68 keeps its own call site. Tags only while the reader records or draws live (origin_intern.h g_on).
#pragma once

#include <rex/cvar.h>
#include <rex/hook.h>
#include <rex/ppc/context.h>

#include <cstdint>

#include "renderer_adapter/origin_intern.h"

REXCVAR_DECLARE(bool, wwe2k14_draw_origin);

namespace wwe2k14::draw_origin_w13 {

inline uint32_t Ld32(const uint8_t* base, uint32_t a) {
  const uint8_t* p = base + a;
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}
inline void St32(uint8_t* base, uint32_t a, uint32_t v) {
  uint8_t* p = base + a;
  p[0] = uint8_t(v >> 24), p[1] = uint8_t(v >> 16), p[2] = uint8_t(v >> 8), p[3] = uint8_t(v);
}

// Opened at the top of a recorder hook: tags the record for the copy, restores the caller's word when the hook returns (2K14 RecordTag).
class RecordTag {
 public:
  RecordTag(PPCContext& ctx, uint8_t* base, uint32_t op) : base_(base) {
    if (!rdr_adapter::origin::g_on.load(std::memory_order_relaxed) || !REXCVAR_GET(wwe2k14_draw_origin)) return;
    const uint32_t rec = ctx.r3.u32;
    if (rec < 0x10000u || rec >= 0xC0000000u) return;  // never a physical view: the scratch records live on stacks / heaps
    rdr_adapter::origin::Key k;
    k.op = op;
    k.call_site = uint32_t(ctx.lr) - 4;
    const uint32_t tag = rdr_adapter::origin::Global().Intern(k);
    at_ = rec + 12;
    saved_ = Ld32(base, at_);
    St32(base, at_, tag);
  }
  ~RecordTag() {
    if (at_) St32(base_, at_, saved_);
  }
  RecordTag(const RecordTag&) = delete;
  RecordTag& operator=(const RecordTag&) = delete;

 private:
  uint8_t* base_ = nullptr;
  uint32_t at_ = 0, saved_ = 0;
};

// Replay: the handler's run sees the record's tag (2K14 ReplayTag); cleared after, so a draw outside a tagged record is never named.
class ReplayTag {
 public:
  ReplayTag(const PPCContext& ctx, const uint8_t* base, uint32_t op) {
    if (!rdr_adapter::origin::g_on.load(std::memory_order_relaxed) || !REXCVAR_GET(wwe2k14_draw_origin)) return;
    const uint32_t rec = ctx.r3.u32;
    if (rec < 0x10000u) return;
    rdr_adapter::origin::t_replay_tag = Ld32(base, rec + 12);
    rdr_adapter::origin::t_replay_op = op;
  }
  ~ReplayTag() {
    rdr_adapter::origin::t_replay_tag = 0;
    rdr_adapter::origin::t_replay_op = 0;
  }
  ReplayTag(const ReplayTag&) = delete;
  ReplayTag& operator=(const ReplayTag&) = delete;
};

// The same as RecordTag for a hook that is not RAII-shaped (crowd_options.cpp's op-15 recorder hook): token = (at << 32) | saved word.
inline uint64_t OpenTag(PPCContext& ctx, uint8_t* base, uint32_t op) {
  if (!rdr_adapter::origin::g_on.load(std::memory_order_relaxed) || !REXCVAR_GET(wwe2k14_draw_origin)) return 0;
  const uint32_t rec = ctx.r3.u32;
  if (rec < 0x10000u || rec >= 0xC0000000u) return 0;
  rdr_adapter::origin::Key k;
  k.op = op;
  k.call_site = uint32_t(ctx.lr) - 4;
  const uint32_t tag = rdr_adapter::origin::Global().Intern(k);
  const uint32_t at = rec + 12, saved = Ld32(base, at);
  St32(base, at, tag);
  return (uint64_t(at) << 32) | saved;
}
inline void CloseTag(uint8_t* base, uint64_t token) {
  if (token >> 32) St32(base, uint32_t(token >> 32), uint32_t(token));
}

}  // namespace wwe2k14::draw_origin_w13

REX_EXTERN(__imp__sub_82B03F20);
REX_HOOK_RAW(sub_82B03F20) {  // op 19 recorder (k14:sub_82C1B350)
  wwe2k14::draw_origin_w13::RecordTag tag(ctx, base, 19);
  __imp__sub_82B03F20(ctx, base);
}
REX_EXTERN(__imp__sub_82ABDE60);
REX_HOOK_RAW(sub_82ABDE60) {  // op 68 recorder (k14:sub_82BCBDD8)
  wwe2k14::draw_origin_w13::RecordTag tag(ctx, base, 68);
  __imp__sub_82ABDE60(ctx, base);
}
REX_EXTERN(__imp__sub_82AA3AA0);
REX_HOOK_RAW(sub_82AA3AA0) {  // op 15 replay (k14:sub_82BB41E8)
  wwe2k14::draw_origin_w13::ReplayTag tag(ctx, base, 15);
  __imp__sub_82AA3AA0(ctx, base);
}
REX_EXTERN(__imp__sub_82B03EC8);
REX_HOOK_RAW(sub_82B03EC8) {  // op 19 replay (k14:sub_82C1B2F8)
  wwe2k14::draw_origin_w13::ReplayTag tag(ctx, base, 19);
  __imp__sub_82B03EC8(ctx, base);
}
REX_EXTERN(__imp__sub_82AA3DF8);
REX_HOOK_RAW(sub_82AA3DF8) {  // op 68 replay (k14:sub_82BB4540)
  wwe2k14::draw_origin_w13::ReplayTag tag(ctx, base, 68);
  __imp__sub_82AA3DF8(ctx, base);
}
