// Louder entrance music (launcher: GAME -> Entrance music). Hand-written; not generated.
//
// The game has four volumes (its options menu, 0 to 10, all at 10 to begin with) and hands them to its sound engine in
// sub_8318CEC0: 0 sound effects and crowd, 1 music, 2 voices, 3 cinematics, each 0.0 to 1.0. Music is at the top already and
// entrance music has no level of its own, so during an entrance the crowd and the voices are turned down instead, and the
// whole mix is turned up a little (the 5.1 -> stereo fold leaves about 4.6 dB of room). The game's own settings and the
// save are not changed. WWE13_MUSIC_BOOST: 1 louder, 2 much louder, else off (as the game has it).
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include <rex/audio/downmix.h>
#include <rex/logging.h>
#include <rex/ppc/context.h>
#include "rex_compat.h"

extern "C" PPC_FUNC(__imp__sub_8318CEC0);  // (sound engine object, volume in f1, channel in r5)

namespace {
struct Level { double effects, voices; float output; };
const Level* Boost() {
  static const Level* const level = []() -> const Level* {
    static const Level kLevels[2] = {{0.8, 0.9, 1.25f}, {0.6, 0.75, 1.4f}};
    const char* e = std::getenv("WWE13_MUSIC_BOOST");
    const int n = e ? std::atoi(e) : 0;
    if (n < 1 || n > 2) return nullptr;
    rex::audio::SetOutputGain(kLevels[n - 1].output);
    REXLOG_INFO("[wwe13-music] louder entrance music: level {}", n);
    return &kLevels[n - 1];
  }();
  return level;
}

std::mutex g_lock;
bool g_entrance = false;
uint32_t g_object = 0;
double g_set[4] = {1, 1, 1, 1};  // (what the game last asked for)
bool g_known[4] = {};

double Scaled(const Level& l, uint32_t channel, double v) {
  if (!g_entrance) return v;
  return channel == 0 ? v * l.effects : channel == 2 ? v * l.voices : v;
}
}  // namespace

extern "C" PPC_FUNC(sub_8318CEC0) {
  const Level* l = Boost();
  if (l && ctx.r5.u32 < 4) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_object = ctx.r3.u32;
    g_set[ctx.r5.u32] = ctx.f1.f64;
    g_known[ctx.r5.u32] = true;
    ctx.f1.f64 = Scaled(*l, ctx.r5.u32, ctx.f1.f64);
  }
  __imp__sub_8318CEC0(ctx, base);
}

// present_interval.cpp: an entrance scene starts (sub_82AA65B0) / the match or a menu starts (sub_82AA6650, also called when
// there was none).
void wwe13_entrance_volume(PPCContext& ctx, uint8_t* base, bool entrance) {
  const Level* l = Boost();
  if (!l) return;
  std::lock_guard<std::mutex> hold(g_lock);
  if (entrance == g_entrance) return;
  g_entrance = entrance;
  REXLOG_INFO("[wwe13-music] entrance {}", entrance ? "starts: crowd and voices down" : "over: crowd and voices back");
  for (uint32_t channel : {0u, 2u}) {
    if (!g_known[channel]) continue;
    PPCContext c = ctx;
    c.r3.u64 = g_object, c.r5.u64 = channel;
    c.f1.f64 = Scaled(*l, channel, g_set[channel]);
    __imp__sub_8318CEC0(c, base);
  }
}
