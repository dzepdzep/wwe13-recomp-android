// WWE '13 port: the guest frame counter (VdSwap) that the D3D layer reads. With the 2K14 reader built in
// (WWE13_K14_READER), 2K14's whole frame_stats.h from k14rdr instead (one copy for both include paths).
#pragma once
#if defined(WWE13_K14_READER) && WWE13_K14_READER
#include "../../k14rdr/src/frame_stats.h"
#else
#include <atomic>
#include <cstdint>
namespace wwe2k14 {
inline std::atomic<uint64_t> g_guest_frame{0};
}
#endif
