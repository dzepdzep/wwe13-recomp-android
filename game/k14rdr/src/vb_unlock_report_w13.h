// WWE '13 port of 2K14's src/vb_unlock_report.h (android-v0.4.4, Jarrod, BSD 3-Clause): the game's vertex / index buffer unlock tells the
// 2K14 renderer's reader that the CPU finished writing the buffer (host_write::NoteBy -> the reader's written-page marks; the guest model
// reader's unlock ring). Without it the reader keeps the first copy it read of a buffer the CPU rewrites in place: the Undertaker's Havok
// cloth coat (shoulders, back and tails; its sleeves are GPU-skinned) was drawn from stale vertices and did not show (2026-11-30).
//
// WWE '13 addresses (tools/k14port rest_map_v2.tsv, sim 1.00; listings checked): the VB unlock 2K14 sub_82CACE50 = sub_82B94970
// (lwz r11,24(r3); rlwinm r4,r11,0,0,29; b 0x82B94560 = the generic resource flush), the IB unlock 2K14 sub_82CACF10 = sub_82B94A30
// (lwz r4,24(r3); b 0x82B94560). The buffer object is the Xbox 360 D3D one in both games: +24 the data address | fetch type bits,
// +28 the byte size in bits 2-25 (& 0x03FFFFFC).
// Flip 2 (2026-11-30): ~62 unlocks a frame (~620 KB, the biggest 48 KB) in a match; the coat whole; the match 60 fps with no late
// frames; the Undertaker's fog entrance ~58.8 fps mean (60.0 before: those buffers were not re-read at all).
#pragma once

#include <cstdint>

#include <rex/hook.h>
#include <rex/ppc/context.h>
#include <rex/system/xmemory.h>

#include "host_write.h"
#include "scene_live/buffer_unlock_log.h"

REX_EXTERN(__imp__sub_82B94970);
REX_EXTERN(__imp__sub_82B94A30);

namespace wwe13::vb_unlock_report {
inline uint32_t Ld32(uint8_t* base, uint32_t at) {
  const uint8_t* q = rex::memory::GuestPtr(base, at);
  return (uint32_t(q[0]) << 24) | (uint32_t(q[1]) << 16) | (uint32_t(q[2]) << 8) | uint32_t(q[3]);
}
}  // namespace wwe13::vb_unlock_report

REX_HOOK_RAW(sub_82B94970) {  // VB unlock (k14:sub_82CACE50)
  const uint32_t object = ctx.r3.u32;
  const uint32_t data = object ? wwe13::vb_unlock_report::Ld32(base, object + 24) & ~3u : 0;
  const uint32_t bytes = object ? wwe13::vb_unlock_report::Ld32(base, object + 28) & 0x03FFFFFCu : 0;
  __imp__sub_82B94970(ctx, base);
  if (data && bytes) wwe2k14::host_write::NoteBy(data, bytes, wwe2k14::host_write::Writer::VertexUnlock);
  if (data) rdr_scene::live::unlocklog::Note(data);
}

REX_HOOK_RAW(sub_82B94A30) {  // IB unlock (k14:sub_82CACF10): only the guest model reader's ring, as in 2K14
  const uint32_t object = ctx.r3.u32;
  const uint32_t data = object ? wwe13::vb_unlock_report::Ld32(base, object + 24) & ~3u : 0;
  __imp__sub_82B94A30(ctx, base);
  if (data) rdr_scene::live::unlocklog::Note(data);
}
