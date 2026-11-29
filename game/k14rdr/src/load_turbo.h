// WWE '13 port: 2K14's load_turbo.h (the load-time turbo, its in-game window) is not ported. owner_timing.h reads only its in-game
// window flag; it stays false (owner_timing's vblank catch-up and load batch then behave as with the turbo off).
#pragma once
#include <atomic>
namespace wwe2k14 {
inline std::atomic<bool>& g_load_turbo_ingame_window() {
  static std::atomic<bool> window{false};
  return window;
}
}  // namespace wwe2k14
