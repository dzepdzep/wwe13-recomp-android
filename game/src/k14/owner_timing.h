// WWE '13 port: owner mode's timing (2K14's src/owner_timing.h: the game's fences, interrupts and flips answered by our own guest thread
// instead of the old command processor). Reader builds take 2K14's file (k14rdr/src/owner_timing.h, WWE '13 addresses via apply_map.py);
// every switch is off by default (--wwe2k14_owner_timing, --wwe2k14_owner_no_ring, ... d3d_layer_glue.cpp). Other builds keep the stub:
// the four hooks answer "not handled" and d3d_noring.h runs its own path.
#pragma once
#if defined(WWE13_K14_READER)
#include "../../k14rdr/src/owner_timing.h"
#else
namespace wwe2k14::owner_timing {
inline bool Fence(PPCContext&, uint8_t*) { return false; }
inline bool Interrupt(PPCContext&, uint8_t*) { return false; }
inline bool Flip(PPCContext&, uint8_t*) { return false; }
inline bool Submit(PPCContext&, uint8_t*) { return false; }
}  // namespace wwe2k14::owner_timing
#endif
