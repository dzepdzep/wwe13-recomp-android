// WWE '13: crowd signs of a superstar whose sign pictures are not in the game. Hand-written; not generated.
//
// A match has 16 signs, a table of (picture, superstar) pairs at 0x8347C578 (sub_8254FC30 / sub_8254F720): up to 4 of
// each superstar's own (his record's u16 at 0xfe, 0x100, 0x102, 0x104: id * 10 + 1..4), the rest general ones (ids
// 6001, 6011, ... 6151, and for some shows 7001 ... 7151). sub_825584A8(object, sign, picture, superstar) loads one from
// the pack chEtc.pac CHAR/DSBD (a PACH: little-endian ids in rising order, +0 of the object; 10000 and up: painted by the
// player). A picture that is not there: the game takes the first sign loaded so far, and with none loaded yet the sign
// stays without a picture. Mod wrestlers have the numbers but no pictures, and the superstars' signs come first in the
// table. Here such a sign gets one of the general pictures; it still belongs to the superstar (his fans hold it up). A
// mod that brings the pictures under the right numbers is used as it is.
// WWE13_SIGN_FALLBACK=0: off.
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include <rex/logging.h>
#include <rex/ppc/context.h>
#include "rex_compat.h"

namespace {
uint32_t Le32(uint8_t* base, uint32_t at) { return __builtin_bswap32(uint32_t(PPC_LOAD_U32(at))); }

bool HasPicture(uint8_t* base, uint32_t pack, uint32_t id) {
  uint32_t lo = 0, hi = Le32(base, pack + 4);
  while (lo < hi) {
    const uint32_t mid = (lo + hi) / 2, v = Le32(base, pack + 8 + mid * 12);
    if (v == id) return true;
    if (v < id) lo = mid + 1;
    else hi = mid;
  }
  return false;
}
}  // namespace

extern "C" PPC_FUNC(__imp__sub_825584A8);
extern "C" PPC_FUNC(sub_825584A8) {
  static const bool on = [] { const char* e = std::getenv("WWE13_SIGN_FALLBACK"); return !e || *e != '0'; }();
  const uint32_t object = ctx.r3.u32, sign = ctx.r4.u32, picture = ctx.r5.u32;
  const uint32_t pack = on && object && sign < 16 && picture < 10000 ? uint32_t(PPC_LOAD_U32(object)) : 0;
  // ("PACH"; a count that is not one: leave it to the game)
  if (pack && PPC_LOAD_U32(pack) == 0x50414348 && Le32(base, pack + 4) - 1 < 0x4000 && !HasPicture(base, pack, picture)) {
    uint32_t use = 0;
    for (uint32_t k = 0; k < 16 && !use; ++k)
      if (const uint32_t id = 6001 + (sign * 5 + k) % 16 * 10; HasPicture(base, pack, id)) use = id;
    static std::atomic<int> logged{0};
    if (logged++ < 48)
      REXLOG_INFO("[wwe13-signs] sign {}: no picture {} for superstar {}, general picture {} instead", sign, picture, ctx.r6.u32, use);
    if (use) ctx.r5.u64 = use;
  }
  __imp__sub_825584A8(ctx, base);
}
