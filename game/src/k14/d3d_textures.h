// WWE '13 port: stage 4 (texture objects). With WWE13_K14_READER the 2K14 registry (k14rdr/src/d3d_textures.h, its create / destroy /
// lock / unlock-flush / unmap / D3DX-load hooks; the movie-plane flush is not mapped yet) is used: its hooks also feed the adapter
// reader's texture table. Without it, the old stub (no hooks): the game builds exactly as v1.0.6.
#pragma once
#if defined(WWE13_K14_READER) && WWE13_K14_READER
#include "../../k14rdr/src/d3d_textures.h"
#else
#include <rex/cvar.h>
REXCVAR_DECLARE(int32_t, wwe2k14_d3d_textures);
namespace wwe2k14::d3d_tex {
inline void OnDraw(uint8_t*, uint32_t, uint64_t) {}
}
#endif  // WWE13_K14_READER
