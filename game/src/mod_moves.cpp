// Mod moves: motions for move ids WWE '13 never had.
//
// Before motion groups are loaded (the move-set editor's categories, matches), the game builds a bitset of the move ids
// whose motion records it keeps: sub_828F3630(bitset, category, extra list) and sub_828EE328(?, bitset, ?, category, ?)
// fill it from id lists and (first id, count) ranges written into the executable's code, one set per category, through
// sub_82460C20(id, bitset) (bit id of a 64 K bitset). A record whose id is not in the set is left out, so a new move id
// (charport's moves09.py: a copy of a WWE '13 move under a free id, with its motion in the same groups) stood still:
// Arm Drag 1 (50322) played, an exact copy of it under 50601 did not (2026-12-01). Strikes and taunts were not affected
// (their groups are kept whole).
//
// A mod folder (REX_MOD_OVERLAYS) may hold moves.txt: one line per move it adds, "<new id> <base id>" (# comments; the
// base: the WWE '13 move the new one copies, whose groups hold the new motion too). After either builder runs, a new
// id's bit is set wherever its base's is. (Set in every category at first, a new id also sat in tables whose groups do
// not hold it, without a record, and the attacker's part of a grapple did not play - the victim's did.) A line with one
// id is set everywhere. WWE13_MOD_MOVES=0: off.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <rex/logging.h>
#include <rex/ppc/context.h>
#include "rex_compat.h"

namespace {

struct ModMove { uint16_t id, base; };

std::vector<ModMove> LoadModMoveIds() {
  std::vector<ModMove> ids;
  const char* overlays = std::getenv("REX_MOD_OVERLAYS");
  if (!overlays) return ids;
  std::string rest(overlays);
  size_t start = 0;
  while (start <= rest.size()) {
    size_t sep = rest.find(';', start);
    if (sep == std::string::npos) sep = rest.size();
    const std::string folder = rest.substr(start, sep - start);
    start = sep + 1;
    if (folder.empty()) continue;
    FILE* f = std::fopen((folder + "/moves.txt").c_str(), "rb");
    if (!f) continue;
    std::string text;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    size_t i = 0;
    while (i < text.size()) {  // a line: its numbers up to '#' or the line end
      std::vector<unsigned> nums;
      while (i < text.size() && text[i] != '\n' && text[i] != '#') {
        if (text[i] >= '0' && text[i] <= '9') {
          unsigned v = 0;
          while (i < text.size() && text[i] >= '0' && text[i] <= '9') v = v * 10 + unsigned(text[i++] - '0');
          nums.push_back(v);
          continue;
        }
        ++i;
      }
      while (i < text.size() && text[i] != '\n') ++i;
      ++i;
      if (!nums.empty() && nums[0] > 0 && nums[0] < 65536)
        ids.push_back({uint16_t(nums[0]), uint16_t(nums.size() > 1 && nums[1] < 65536 ? nums[1] : 0)});
    }
  }
  REXLOG_INFO("[wwe13-moves] {} mod move id(s) from moves.txt", ids.size());
  return ids;
}

const std::vector<ModMove>& ModMoveIds() {
  static const std::vector<ModMove> ids = [] {
    const char* e = std::getenv("WWE13_MOD_MOVES");
    if (e && *e == '0') return std::vector<ModMove>();
    return LoadModMoveIds();
  }();
  return ids;
}

void AddModMoves(uint8_t* base, uint32_t bitset, uint32_t category, const char* who) {
  const std::vector<ModMove>& ids = ModMoveIds();
  if (!bitset || ids.empty()) return;
  auto bit = [&](uint32_t id) { return (PPC_LOAD_U32(bitset + (id >> 5) * 4) >> (id & 31)) & 1u; };
  int added = 0;
  for (const ModMove& m : ids) {
    if (m.base && !bit(m.base)) continue;  // (only where the base move's motion is kept)
    const uint32_t word = bitset + (uint32_t(m.id) >> 5) * 4;
    PPC_STORE_U32(word, PPC_LOAD_U32(word) | (1u << (m.id & 31)));
    ++added;
  }
  static int logged = 0;
  if (added && logged++ < 20) REXLOG_INFO("[wwe13-moves] {} category {}: +{} mod move id(s)", who, category, added);
}

}  // namespace

// Diagnostics (WWE13_MOD_MOVES_DIAG=1): sub_8235B488(manager, bitset, n) builds table n: at manager + n * 16 the
// entries (12 bytes, u16 id first), two arrays of a word per entry (+4, +8) and the count (+12). Each call logs where
// the mod ids and a reference id (50322) sit and what their two words hold, so a table that never gets a record for
// a new id shows up.
namespace {
struct Watch { uint32_t block; uint32_t index; uint16_t id; };
std::vector<Watch> g_watch;
bool Diag() {
  static const bool on = [] { const char* e = std::getenv("WWE13_MOD_MOVES_DIAG"); return e && *e == '1'; }();
  return on;
}
void DumpWatch(uint8_t* base, const char* when) {
  for (const Watch& w : g_watch) {
    const uint32_t a4 = PPC_LOAD_U32(w.block + 4), a8 = PPC_LOAD_U32(w.block + 8);
    REXLOG_INFO("[wwe13-moves] {} table {:08X} id {} #{}: +4 {:08X} +8 {:08X}", when, w.block, w.id, w.index,
                a4 ? PPC_LOAD_U32(a4 + w.index * 4) : 0, a8 ? PPC_LOAD_U32(a8 + w.index * 4) : 0);
  }
}
}  // namespace

extern "C" PPC_FUNC(__imp__sub_8235B488);
extern "C" PPC_FUNC(sub_8235B488) {
  const uint32_t mgr = ctx.r3.u32, n = ctx.r5.u32;
  if (Diag()) DumpWatch(base, "before");
  __imp__sub_8235B488(ctx, base);
  if (!Diag() || n >= 47) return;
  const uint32_t block = mgr + n * 16;
  const uint32_t entries = PPC_LOAD_U32(block), count = PPC_LOAD_U32(block + 12);
  REXLOG_INFO("[wwe13-moves] table {} at {:08X}: {} entries", n, block, count);
  if (!entries) return;
  for (uint32_t i = 0; i < count && i < 20000; ++i) {
    const uint16_t id = PPC_LOAD_U16(entries + i * 12);
    bool want = id == 50322;
    for (const ModMove& m : ModMoveIds()) want = want || m.id == id;
    if (!want) continue;
    bool seen = false;
    for (const Watch& w : g_watch) seen = seen || (w.block == block && w.id == id);
    if (!seen && g_watch.size() < 64) g_watch.push_back({block, i, id});
  }
}

extern "C" PPC_FUNC(__imp__sub_828F3630);
extern "C" PPC_FUNC(sub_828F3630) {
  const uint32_t bitset = ctx.r3.u32, category = ctx.r4.u32;
  __imp__sub_828F3630(ctx, base);
  if (Diag()) DumpWatch(base, "828F3630");
  AddModMoves(base, bitset, category, "sub_828F3630");
}

extern "C" PPC_FUNC(__imp__sub_828EE328);
extern "C" PPC_FUNC(sub_828EE328) {
  const uint32_t bitset = ctx.r4.u32, category = ctx.r6.u32;
  __imp__sub_828EE328(ctx, base);
  AddModMoves(base, bitset, category, "sub_828EE328");
}
