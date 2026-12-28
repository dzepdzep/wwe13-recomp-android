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
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include <fmt/format.h>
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

// The WWE '13 move a mod wrestler does instead of a converted one with WWE13_MOD_NEW_MOVES=0 (0: no change). SvR's converted grapples froze both
// wrestlers in matches (Gordbuster 2, 2026-12-01; the Hardys after a running move, 2026-12-26: the match goes on around
// them), so roster_mods.cpp put each one's base move in the moveset until the converted ones were sorted out. Taunts
// (37000-37499) always worked and stay.
uint16_t wwe13_mod_move_base(uint16_t id) {
  if (id >= 37000 && id < 37500) return 0;
  for (const ModMove& m : ModMoveIds())
    if (m.id == id && m.base != id) return m.base;
  return 0;
}
// How the converted moves are used (WWE13_MOD_NEW_MOVES):
// 0: not at all, the wrestler does the WWE '13 move.
// 1 (default since test26): under their own ids. The freezes under them came from missing rows in the DLC's move database and
//    from lists read from the wrong place, both repaired (mod_dlc.cpp, modmerge.cpp): test25 and test26 on the Flip 2 without one.
// 3: the moveset keeps the WWE '13 move and the game runs that one (its id decides everything), only the motion that plays
//    is the new one. 50483 on 50320 ran to its end and both wrestlers left it like any move (2026-12-28).
// 4: like 3, and the move's timed events (hits, sounds, falls) are the converted move's too, which are timed to it.
static int NewMovesMode() {
  static const int mode = [] { const char* e = std::getenv("WWE13_MOD_NEW_MOVES"); return e && *e ? std::atoi(e) : 1; }();
  return mode;
}
bool wwe13_mod_new_moves() { return NewMovesMode() == 1; }

// Which superstar does which converted move (roster_mods.cpp, from roster.txt): only they get the new motion, whoever
// else does the same WWE '13 move keeps its own.
namespace {
struct StarMove { uint16_t star, base, id; };
std::vector<StarMove> g_star_moves;
std::mutex g_star_moves_lock;
}  // namespace
void wwe13_mod_star_move(uint16_t star, uint16_t base_id, uint16_t id) {
  const std::lock_guard<std::mutex> hold(g_star_moves_lock);
  for (const StarMove& m : g_star_moves)
    if (m.star == star && m.base == base_id) return;  // (two converted moves on one WWE '13 move: the first)
  g_star_moves.push_back({star, base_id, id});
  if (NewMovesMode() >= 3) REXLOG_INFO("[wwe13-moves] superstar {}: {} looks like {}", star, base_id, id);
}
uint16_t wwe13_mod_move_new(uint16_t base_id) {  // the first converted move that copies this one (no taunts)
  if (!base_id) return 0;
  for (const ModMove& m : ModMoveIds())
    if (m.base == base_id && wwe13_mod_move_base(m.id) == base_id) return m.id;
  return 0;
}
static uint16_t StarMoveFor(uint32_t star, uint16_t base_id) {
  const std::lock_guard<std::mutex> hold(g_star_moves_lock);
  for (const StarMove& m : g_star_moves)
    if (m.star == star && m.base == base_id) return m.id;
  return 0;
}
// A match keeps only the motions whose ids are in the set it hands to sub_8235B488: with modes 3 and 4 no moveset names
// the new ids, so their motions were not there (five of six in test23: "255 frames" = the game's "no such motion"). Each
// is added where the move it stands for is, and only those some mod wrestler does (all of them everywhere ran out of memory).
static void KeepStarMoves(uint8_t* base, uint32_t bitset, uint32_t table) {
  if (!bitset || NewMovesMode() < 3) return;
  const std::lock_guard<std::mutex> hold(g_star_moves_lock);
  std::string added;
  for (const StarMove& m : g_star_moves) {
    if (!((PPC_LOAD_U32(bitset + (uint32_t(m.base) >> 5) * 4) >> (m.base & 31)) & 1u)) continue;
    const uint32_t word = bitset + (uint32_t(m.id) >> 5) * 4, bit = 1u << (m.id & 31);
    if (PPC_LOAD_U32(word) & bit) continue;
    PPC_STORE_U32(word, PPC_LOAD_U32(word) | bit);
    added += " " + std::to_string(m.id);
  }
  if (!added.empty()) REXLOG_INFO("[wwe13-moves] table {} keeps the motions of{} too", table, added);
}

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

// Matches (2026-12-01, Odin 2 Portal, test movesets with one new move in every grapple slot): the two builders below
// are not used; the match passes its own bitset here (r4, one bit per id that becomes an entry: 1114 / 7688 / 1504 ...),
// and its move table (table 1) already has the new ids set, their two record words filled like the game's own moves
// (frame dumps below). Adding the mod ids to every bitset here made matches keep far more and run out of physical memory
// at load (a crash): not done. Yet Gordbuster 2 (moves09's 50484, a copy of 50140) still froze in its grapple's start in a
// match (both wrestlers still ~5 s, then they broke off), and a Hardys move left a match stuck: open (moves09's data).
extern "C" PPC_FUNC(__imp__sub_8235B488);
extern "C" PPC_FUNC(sub_8235B488) {
  const uint32_t mgr = ctx.r3.u32, n = ctx.r5.u32;
  if (Diag()) DumpWatch(base, "before");
  if (n < 47 && !PPC_LOAD_U32(mgr + (n + 188) * 4)) KeepStarMoves(base, ctx.r4.u32, n);  // (not when the table is there)
  __imp__sub_8235B488(ctx, base);
  if (!Diag() || n >= 47) return;
  const uint32_t block = mgr + n * 16;
  const uint32_t entries = PPC_LOAD_U32(block), count = PPC_LOAD_U32(block + 12);
  REXLOG_INFO("[wwe13-moves] table {} at {:08X}: {} entries", n, block, count);
  if (!entries) return;
  {  // (the table's ids as ranges: what each table holds)
    std::string s;
    uint32_t a = 0, b = 0;
    int runs = 0;
    for (uint32_t i = 0; i <= count && i < 20000; ++i) {
      const uint32_t id = i < count ? PPC_LOAD_U16(entries + i * 12) : 0xFFFFFFFF;
      if (i && id == b + 1) {
        b = id;
        continue;
      }
      if (i) {
        if (runs++ < 400) s += (a == b ? std::to_string(a) : std::to_string(a) + "-" + std::to_string(b)) + " ";
      }
      a = b = id;
    }
    REXLOG_INFO("[wwe13-moves] table {} ids ({} runs): {}", n, runs, s);
  }
  int base_moves = 0;
  for (uint32_t i = 0; i < count && i < 20000; ++i) {
    const uint16_t id = PPC_LOAD_U16(entries + i * 12);
    bool mod = false;
    for (const ModMove& m : ModMoveIds()) mod = mod || m.id == id;
    // (the mod ids, and a few of the game's own grapples beside them to compare)
    const bool want = id == 50322 || id == 50484 || id == 40040 || (!mod && id >= 50100 && id < 50500 && base_moves++ < 4);
    if (!want) continue;
    bool seen = false;
    for (const Watch& w : g_watch) seen = seen || (w.block == block && w.id == id);
    if (!seen && g_watch.size() < 64) g_watch.push_back({block, i, id});
  }
}

// How a match plays the mod's own motions: the start (sub_823824B0: the quick record of the even slot, or the exact one of
// the odd slot when it is there already), the change to the exact one (sub_823845D8) and the end. Both records must be the
// same motion, equally long (charport/matchfix.py): with the base's motion in the even slot the wrestlers changed moves
// halfway, and the match stood still (the Hardys, 2026-12-27). With both right, a move for two from its first frame still
// left the match standing in its last pose (54043, 2026-12-28), so for the mod's moves and the ones they copy:
// - one line at the start and one at the end: frames, and who (guest return address) asked "is the motion over?"
//   (sub_823BCC80, the player's vtable [5]) how often, with how many times yes;
// - the net: a mod move well past its end that still does not count as over (its blend or its position correction is not
//   used up) is declared over, with what held it (WWE13_MOVE_NET=0: off);
// - the first few ends of both kinds: the words of the motion player and the wrestler (WWE13_MOVE_WORDS=0: off), again
//   when a mod move goes on 1.5 s after its end.
// WWE13_MOD_NEW_MOVES=3 / 4: the id is changed only while the motion's record is looked up (NewMovesMode above).
// Player: +16 key (u16 id, phase, role), +56 frame, +60 step, +64 length, +284 / +288 waiting for the exact record / its id,
// +320 blending, +340 of +344 + 348, +368 hold, +464 / +472 position still to be made up, +592 the wrestler.
namespace {
bool Taunt(uint16_t id) { return id >= 37420 && id < 37450; }
bool Ours(uint16_t id) {
  if (Taunt(id)) return !ModMoveIds().empty();
  for (const ModMove& m : ModMoveIds())
    if (m.id == id) return true;
  return false;
}
uint16_t NewOf(uint16_t id) {  // the first new move that copies this one
  if (!id) return 0;
  for (const ModMove& m : ModMoveIds())
    if (m.base == id && m.id != id && !Taunt(m.id)) return m.id;
  return 0;
}
bool EnvOn(const char* name) {
  const char* e = std::getenv(name);
  return !e || *e != '0';
}
int g_motion_lines = 0;
constexpr int kMotionLines = 2000;
constexpr uint32_t kWrestlerPlayer = 0x82012690;  // (its vtable)

struct Play {
  uint32_t player = 0, key = 0;
  uint16_t swapped = 0;  // (mode 3: the id whose motion plays)
  bool told = false;  // (whose events: logged)
  bool ours = false, ended = false, late = false, still = false, idle = false, forced = false;
  uint32_t asks = 0, yes = 0, same = 0;
  uint32_t who[4] = {};
  float frame = 0, length = 0;
  std::chrono::steady_clock::time_point seen;
};
Play g_plays[32];
std::mutex g_plays_lock;

Play* Find(uint32_t player) {  // (g_plays_lock held)
  for (Play& p : g_plays)
    if (p.player == player) return &p;
  return nullptr;
}
float F(uint8_t* base, uint32_t a) { return std::bit_cast<float>(uint32_t(PPC_LOAD_U32(a))); }
std::string Name(const Play& p) {
  std::string s = fmt::format("{:08X} {} {:04X}", p.player, p.key >> 16, p.key & 0xFFFF);
  if (p.swapped) s += fmt::format(" (motion of {})", p.swapped);
  return s;
}
std::string Asked(const Play& p) {
  std::string s = fmt::format("asked {}x, yes {}x", p.asks, p.yes);
  for (uint32_t w : p.who)
    if (w) s += fmt::format(" {:08X}", w);
  return s;
}
std::string Fields(uint8_t* base, uint32_t a) {
  const uint32_t w = PPC_LOAD_U32(a + 592), act = w ? PPC_LOAD_U32(w + 28) : 0, req = PPC_LOAD_U32(a + 616);
  return fmt::format("frame {} step {} of {}, blend {} {}+{}/{} hold {}, left {} {}, curve {:08X}/{}, flags {:08X}, act {:08X}, speed {} {} {} {} {}, "
                     "request {:08X}",
                     F(base, a + 56), F(base, a + 60), F(base, a + 64), PPC_LOAD_U32(a + 320), F(base, a + 344), F(base, a + 348),
                     F(base, a + 340), PPC_LOAD_U32(a + 368), F(base, a + 464), F(base, a + 472), PPC_LOAD_U32(a + 580),
                     PPC_LOAD_U32(a + 584), PPC_LOAD_U32(a + 148), act ? PPC_LOAD_U32(act) : 0, w ? F(base, w + 304) : 0,
                     w ? F(base, w + 308) : 0, w ? F(base, w + 312) : 0, w ? F(base, w + 316) : 0, w ? F(base, w + 320) : 0,
                     req);
}
void Words(uint8_t* base, const char* what, uint32_t a, uint32_t bytes) {  // (offset:word, zeros left out)
  if (!a) return;
  std::string s;
  for (uint32_t i = 0; i < bytes; i += 4) {
    if (const uint32_t v = PPC_LOAD_U32(a + i)) s += fmt::format(" {:X}:{:X}", i, v);
    if (s.size() > 1500 || (i + 4 >= bytes && !s.empty())) {
      REXLOG_INFO("[wwe13-words] {} {:08X}{}", what, a, s);
      s.clear();
    }
  }
}
void AllWords(uint8_t* base, uint32_t player) {
  static const bool on = EnvOn("WWE13_MOVE_WORDS");
  if (!on) return;
  const uint32_t w = PPC_LOAD_U32(player + 592);
  Words(base, "player", player, 704);
  if (w) Words(base, "wrestler", w, 3072);
  if (w) Words(base, "act", PPC_LOAD_U32(w + 28), 256);
}
bool InMatch(uint8_t* base, uint32_t player) {
  const uint32_t w = PPC_LOAD_U32(player + 592);
  if (w < 0x40000000) return false;
  if (PPC_LOAD_U32(player) == kWrestlerPlayer) return true;
  for (uint32_t i = 0; i < 9; ++i)  // (the match's wrestlers)
    if (PPC_LOAD_U32(0x83408DC0u + i * 4) == w) return true;
  return false;
}
bool Line() { return g_motion_lines < kMotionLines && ++g_motion_lines; }
// The converted motion a player shows for the WWE '13 move `key` (id, phase, role), 0: the move's own. Role 0 does the
// move: his superstar (wrestler +44 = superstar * 100 + attire) decides. The others follow him, he always starts first.
uint16_t StarMotion(uint8_t* base, uint32_t player, uint32_t key) {
  if (NewMovesMode() < 3 || !InMatch(base, player)) return 0;
  const uint16_t id = uint16_t(key >> 16);
  const uint32_t w = PPC_LOAD_U32(player + 592);
  if ((key & 0xFF) == 0) return StarMoveFor(PPC_LOAD_U32(w + 44) / 100, id);
  const std::lock_guard<std::mutex> hold(g_plays_lock);
  const auto now = std::chrono::steady_clock::now();
  const Play* by = nullptr;
  for (const Play& p : g_plays) {
    if (!p.player || p.player == player || p.key >> 16 != id || (p.key & 0xFF) != 0) continue;
    if (now - p.seen > std::chrono::seconds(1)) continue;
    const uint32_t other = PPC_LOAD_U32(p.player + 592);
    if (PPC_LOAD_U32(w + 2400) == other || PPC_LOAD_U32(other + 2400) == w) return p.swapped;  // (his partner)
    if (!by || p.seen > by->seen) by = &p;
  }
  return by ? by->swapped : 0;
}
// The converted motion now shown under this key (0: none).
uint16_t ShownFor(uint32_t key) {
  if (NewMovesMode() < 3) return 0;
  const std::lock_guard<std::mutex> hold(g_plays_lock);
  const auto now = std::chrono::steady_clock::now();
  for (const Play& p : g_plays)
    if (p.player && p.swapped && p.key == key && now - p.seen < std::chrono::seconds(1)) return p.swapped;
  return 0;
}
thread_local bool t_starting = false;     // in sub_823824B0
thread_local uint32_t t_events_of = 0;    // the player whose events are looked up
}  // namespace

extern "C" PPC_FUNC(__imp__sub_823824B0);
extern "C" PPC_FUNC(sub_823824B0) {
  const uint32_t player = ctx.r3.u32, key = ctx.r5.u32;
  if (!key || ModMoveIds().empty()) {
    __imp__sub_823824B0(ctx, base);
    return;
  }
  const uint16_t id = PPC_LOAD_U16(key);
  uint16_t swapped = StarMotion(base, player, PPC_LOAD_U32(key));
  const uint16_t wanted = swapped;
  const PPCContext saved = ctx;
  t_starting = true;
  if (swapped) PPC_STORE_U16(key, swapped);
  __imp__sub_823824B0(ctx, base);
  if (swapped) {
    PPC_STORE_U16(key, id);
    if (!ctx.r3.u32) {  // (no such motion here - the length is 255 then -: the move's own)
      swapped = 0;
      ctx = saved;
      __imp__sub_823824B0(ctx, base);
    }
  }
  t_starting = false;
  const bool started = ctx.r3.u32 != 0;
  const std::lock_guard<std::mutex> hold(g_plays_lock);
  Play* p = Find(player);
  if (p) {  // (what this player did before)
    if (Line())
      REXLOG_INFO("[wwe13-motion] {} left for {} at frame {} of {}; {}", Name(*p), id, p->frame, p->length, Asked(*p));
    *p = {};
  }
  const bool ours = Ours(id) || swapped;
  if (!ours && !NewOf(id)) return;
  // (only a match's wrestlers: the menus' players are other, smaller objects)
  if (!InMatch(base, player)) return;
  if (!p) p = Find(0);
  if (!p) return;
  p->player = player;
  p->key = PPC_LOAD_U32(key);
  p->swapped = swapped;
  p->ours = ours;
  p->length = F(base, player + 64);
  p->seen = std::chrono::steady_clock::now();
  if (Line())
    REXLOG_INFO("[wwe13-motion] {} starts: superstar {}, {} frames{}{}{}", Name(*p),
                PPC_LOAD_U32(PPC_LOAD_U32(player + 592) + 44) / 100, p->length,
                PPC_LOAD_U32(player + 284) ? ", the exact one follows" : "", started ? "" : " - NO SUCH MOTION",
                wanted && !swapped ? fmt::format(" - {} IS NOT LOADED, the move's own plays", wanted) : "");
}

extern "C" PPC_FUNC(__imp__sub_823845D8);
extern "C" PPC_FUNC(sub_823845D8) {
  const uint32_t player = ctx.r3.u32;
  const bool waiting = PPC_LOAD_U32(player + 284) != 0;
  if (!waiting || ModMoveIds().empty()) {
    __imp__sub_823845D8(ctx, base);
    return;
  }
  const uint16_t id = PPC_LOAD_U16(player + 288), shown = PPC_LOAD_U16(player + 16);
  const float before = F(base, player + 64);
  const bool swap = NewMovesMode() >= 3 && id != shown && wwe13_mod_move_base(id) == shown;
  if (swap) PPC_STORE_U16(player + 16, id);
  __imp__sub_823845D8(ctx, base);
  if (swap) PPC_STORE_U16(player + 16, shown);
  if (PPC_LOAD_U32(player + 284) != 0 || !Ours(id)) return;
  if (Line())
    REXLOG_INFO("[wwe13-motion] {:08X} {} goes on with the exact one at frame {}: {} -> {} frames", player, id,
                F(base, player + 56), before, F(base, player + 64));
}

// How long is this motion? Whoever asks for a WWE '13 move that shows a converted motion gets that one's length (scripts
// and rules wait for "frame >= length": with the longer original's they would wait for good).
extern "C" PPC_FUNC(__imp__sub_8235C8A0);
extern "C" PPC_FUNC(sub_8235C8A0) {
  const uint32_t key = ctx.r4.u32;
  const uint16_t shown = key && !t_starting ? ShownFor(PPC_LOAD_U32(key)) : 0;
  if (!shown) {
    __imp__sub_8235C8A0(ctx, base);
    return;
  }
  const uint16_t id = PPC_LOAD_U16(key);
  const PPCContext saved = ctx;
  PPC_STORE_U16(key, shown);
  __imp__sub_8235C8A0(ctx, base);
  PPC_STORE_U16(key, id);
  if (ctx.r3.s32 >= 0) return;
  ctx = saved;
  __imp__sub_8235C8A0(ctx, base);
}

// The move's start frames, length and windows (mode 4; PRM sub 6 / 7): looked up when a wrestler goes into a move (sub_8252B630, r3 = the wrestler) and when his
// player takes the move over (sub_82398D60, r3 = the player). The converted move's row differs from the original's only in
// its events' frames.
extern "C" PPC_FUNC(__imp__sub_821F8D30);
extern "C" PPC_FUNC(sub_821F8D30) {
  const uint32_t key = ctx.r4.u32;
  uint16_t shown = 0;
  bool tell = false;
  if (t_events_of && key && NewMovesMode() == 4) {
    const std::lock_guard<std::mutex> hold(g_plays_lock);
    if (Play* p = Find(t_events_of); p && p->swapped && p->key == PPC_LOAD_U32(key))
      shown = p->swapped, tell = !p->told, p->told = true;
  }
  if (!shown) {
    __imp__sub_821F8D30(ctx, base);
    return;
  }
  const uint16_t id = PPC_LOAD_U16(key);
  const PPCContext saved = ctx;
  PPC_STORE_U16(key, shown);
  __imp__sub_821F8D30(ctx, base);
  PPC_STORE_U16(key, id);
  const bool found = ctx.r3.u32 && PPC_LOAD_U16(ctx.r3.u32) == shown;
  if (tell && Line())
    REXLOG_INFO("[wwe13-motion] {:08X} {}: events of {}{}", t_events_of, id, shown, found ? "" : " NOT FOUND");
  if (found) return;
  ctx = saved;
  __imp__sub_821F8D30(ctx, base);
}
extern "C" PPC_FUNC(__imp__sub_82398D60);
extern "C" PPC_FUNC(sub_82398D60) {
  const uint32_t before = t_events_of;
  t_events_of = ctx.r3.u32;
  __imp__sub_82398D60(ctx, base);
  t_events_of = before;
}
extern "C" PPC_FUNC(__imp__sub_8252B630);
extern "C" PPC_FUNC(sub_8252B630) {
  const uint32_t before = t_events_of;
  t_events_of = 0;
  if (NewMovesMode() == 4) {
    const uint32_t w = ctx.r3.u32;
    const std::lock_guard<std::mutex> hold(g_plays_lock);
    for (const Play& p : g_plays)
      if (p.player && PPC_LOAD_U32(p.player + 592) == w) t_events_of = p.player;
  }
  __imp__sub_8252B630(ctx, base);
  t_events_of = before;
}

// Every step of a motion.
extern "C" PPC_FUNC(__imp__sub_823BDF68);
extern "C" PPC_FUNC(sub_823BDF68) {
  const uint32_t player = ctx.r3.u32;
  __imp__sub_823BDF68(ctx, base);
  if (ModMoveIds().empty()) return;
  const std::lock_guard<std::mutex> hold(g_plays_lock);
  Play* p = Find(player);
  if (!p || PPC_LOAD_U16(player + 16) != p->key >> 16) return;
  const float frame = F(base, player + 56);
  p->same = frame == p->frame ? p->same + 1 : 0;
  p->frame = frame;
  p->length = F(base, player + 64);
  p->seen = std::chrono::steady_clock::now();
  if (!(p->length > 0) || Taunt(p->key >> 16)) return;
  static int words[2] = {};
  if (!p->ended && frame > p->length) {
    p->ended = true;
    if (Line()) REXLOG_INFO("[wwe13-motion] {} at its end: {}; {}", Name(*p), Fields(base, player), Asked(*p));
    if (words[p->ours]++ < 4) AllWords(base, player);
  }
  const bool late = !p->late && frame > p->length + 90, still = !p->still && p->same >= 180;
  if (late || still) {
    (late ? p->late : p->still) = true;
    if (Line())
      REXLOG_WARN("[wwe13-motion] {} {}: {}; {}", Name(*p), late ? "still on 90 frames after its end" : "stands on one frame",
                  Fields(base, player), Asked(*p));
    static int more = 0;
    if (p->ours && more++ < 4) AllWords(base, player);
  }
}

// Is the motion over? (the player's vtable [5])
extern "C" PPC_FUNC(__imp__sub_823BCC80);
extern "C" PPC_FUNC(sub_823BCC80) {
  const uint32_t player = ctx.r3.u32, from = uint32_t(ctx.lr);
  __imp__sub_823BCC80(ctx, base);
  if (ModMoveIds().empty()) return;
  const std::lock_guard<std::mutex> hold(g_plays_lock);
  Play* p = Find(player);
  if (!p || PPC_LOAD_U16(player + 16) != p->key >> 16) return;
  ++p->asks;
  for (uint32_t& w : p->who) {
    if (w == from) break;
    if (!w) {
      w = from;
      break;
    }
  }
  if (ctx.r3.u32) {
    ++p->yes;
    return;
  }
  static const bool net = EnvOn("WWE13_MOVE_NET");
  const float length = F(base, player + 64);
  if (!net || !p->ours || !(length > 0) || F(base, player + 56) <= length + 30) return;
  if (!p->forced && Line())
    REXLOG_WARN("[wwe13-motion] {} does not count as over 30 frames after its end, declared over: {}; {}", Name(*p),
                Fields(base, player), Asked(*p));
  p->forced = true;
  ctx.r3.u64 = 1;
}

// Every frame shown: a watched motion nobody moves any more (only what was noted here: its player may be gone).
void wwe13_mod_moves_frame(uint8_t* base) {
  static uint32_t n = 0;
  ++n;
  if (Diag() && n % 600 == 0) DumpWatch(base, "frame");
  if (n % 60 || ModMoveIds().empty()) return;
  const std::lock_guard<std::mutex> hold(g_plays_lock);
  const auto now = std::chrono::steady_clock::now();
  for (Play& p : g_plays) {
    if (!p.player || p.idle || now - p.seen < std::chrono::seconds(5)) continue;
    p.idle = true;
    if (Line())
      REXLOG_INFO("[wwe13-motion] {} not moved for 5 s, last at frame {} of {}; {}", Name(p), p.frame, p.length, Asked(p));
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
