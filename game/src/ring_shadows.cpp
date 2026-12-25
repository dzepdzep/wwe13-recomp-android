// WWE '13: wrestler shadows on the ring mat in matches with three or more wrestlers (launcher GRAPHICS; GitHub issue 18).
// --gpu_multi_shadows=true. Off by default: the original game leaves these shadows out. Hand-written; not generated.
//
// sub_8273E320 (2K14 sub_827F6368) makes the plane shadow module (sub_82735388, singleton word 0x835AA4D8) only when
// sub_827298F8 (the wrestlers in the match, at most 6) returns less than 3 and the match structure bytes G+24 / G+19 are
// 0. With the option on, a count of 3-6 reads as 2 for that one test; every other caller gets the real count. The module
// has room: its caster list holds 32 entries and the game skips what does not fit.
#include <cstdint>

#include <rex/cvar.h>
#include <rex/logging.h>
#include "rex_compat.h"

REXCVAR_DEFINE_BOOL(gpu_multi_shadows, false, "WWE13",
                    "Wrestler shadows on the ring mat in matches with 3 to 6 wrestlers (the original game draws them only with 2)");

namespace {
thread_local bool t_module_test = false;
}

extern "C" PPC_FUNC(__imp__sub_827298F8);
extern "C" PPC_FUNC(sub_827298F8) {
  __imp__sub_827298F8(ctx, base);
  if (!t_module_test) return;
  const int32_t n = ctx.r3.s32;
  const bool raise = REXCVAR_GET(gpu_multi_shadows) && n >= 3 && n <= 6;
  REXLOG_INFO("[wwe13-shadows] {} wrestlers: ring mat shadows {}", n, n < 3 ? "by the game's rule" : raise ? "on (option)" : "off (the game's rule)");
  if (raise) ctx.r3.u64 = 2;
}

extern "C" PPC_FUNC(__imp__sub_8273E320);
extern "C" PPC_FUNC(sub_8273E320) {
  t_module_test = true;
  __imp__sub_8273E320(ctx, base);
  t_module_test = false;
  REXLOG_INFO("[wwe13-shadows] plane shadow module 0x{:08X}", PPC_LOAD_U32(0x835AA4D8));
}
