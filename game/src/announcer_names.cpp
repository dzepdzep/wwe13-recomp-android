// Spoken names for mod wrestlers: ring announcer and commentators. Hand-written; not generated.
//
// Both have lines for the game's own superstars only. For a created superstar the player picks up to four recorded name
// parts for the ring announcer and one name for the commentators (Create a Superstar). The two lists are in the file
// /ENEX/LSD, which only the creation menus load: 19 lists of 6-byte entries (u16 number, u16 label text, u16), list 18 the
// ring announcer's (the entry's place in the list is what the superstar's record holds and what the announcer data knows),
// list 5 the commentators' (the entry's number). It is loaded here once on the character select screen, copied and freed.
//
// Ring announcer: sub_829C3680 (a created wrestler enters) and sub_829C3AE0 (he won) put the parts into the announcement;
// sub_829C35D0 / sub_829C3AA8 do the same for a game superstar and only store his id. A mod wrestler without a line of his
// own gets the parts whose labels make up his name, as a created one would. Commentators: sub_829D3900 / sub_829D39F0 give
// the id they know a wrestler by, 1000 + the chosen name for a created one. Nothing is stored in the save.
// WWE13_ANNOUNCE_MODS=0: off.
//
// The announcement (r3): +24 state (5 empty, 0 / 1 / 2 one to three wrestlers, 3 / 4 with a winner), +28 the winner's kind
// (1 game superstar, 2 created), +56 / +60 / +64 "created" per wrestler, and a 32-byte block each at 1568 / 1600 / 1632 and
// 1664 (winner): +4 hometown, +8 count, +12 the four name keys.
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <rex/logging.h>
#include <rex/ppc/context.h>
#include "rex_compat.h"

extern "C" PPC_FUNC(sub_829C81A0);  // (announcer data, id, table) -> sound or 0; table 0: whole superstar lines, 1: name parts
extern "C" PPC_FUNC(sub_821F0000);  // new(size)
extern "C" PPC_FUNC(sub_8283A5A0);  // the lists' object: (memory, path, heap) starts loading
bool wwe13_mod_superstar_name(uint32_t id, std::string* full, std::string* short_name);  // roster_mods.cpp

namespace {
bool On() {
  static const bool on = [] { const char* e = std::getenv("WWE13_ANNOUNCE_MODS"); return !e || *e != '0'; }();
  return on;
}

// letters and digits, upper case ("Mr. Perfect" -> "MRPERFECT")
std::string Plain(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (c >= 'a' && c <= 'z') c = uint8_t(c - 32);
    if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) o += char(c);
  }
  return o;
}

uint32_t AnnouncerData(uint8_t* base) {  // (sub_829BACE8, +36, sub_829CA760)
  const uint32_t a = PPC_LOAD_U32(0x835AE974u);
  const uint32_t b = a ? PPC_LOAD_U32(a + 36) : 0;
  return b ? PPC_LOAD_U32(b + 16) : 0;
}

std::string LabelText(PPCContext& ctx, uint8_t* base, uint32_t id) {
  const uint32_t mgr = PPC_LOAD_U32(0x83408F28u);
  if (!mgr) return {};
  PPCContext c = ctx;
  c.r3.u64 = mgr;
  c.r4.u64 = id;
  const uint32_t fn = PPC_LOAD_U32(PPC_LOAD_U32(mgr) + 20);
  {
    PPCContext& ctx = c;  // (the macro's name for it)
    REX_CALL_INDIRECT_FUNC(fn);
  }
  std::string s;
  if (const uint32_t p = c.r3.u32)
    for (uint32_t i = 0; i < 80; ++i) {
      const char ch = char(PPC_LOAD_U8(p + i));
      if (!ch) break;
      s += ch;
    }
  return s;
}

struct Entry { uint16_t number, label; };
std::mutex g_lock;
std::vector<Entry> g_lists[2];  // (0: the ring announcer's, 1: the commentators')
std::map<std::string, uint32_t> g_names[2];

// label -> number, made once the lists are there (the texts are always loaded)
bool HaveNames(PPCContext& ctx, uint8_t* base) {
  if (!g_names[0].empty()) return true;
  if (g_lists[0].empty()) return false;
  for (int l = 0; l < 2; ++l) {
    std::string line;
    for (size_t i = 0; i < g_lists[l].size(); ++i) {
      const std::string text = LabelText(ctx, base, g_lists[l][i].label), plain = Plain(text);
      if (plain.empty()) continue;
      g_names[l].emplace(plain, l == 0 ? uint32_t(i) : g_lists[l][i].number);
      line += (line.empty() ? "" : ", ") + text;
      if (line.size() > 900) {
        REXLOG_INFO("[wwe13-announce] {}: {}", l ? "commentators" : "ring announcer", line);
        line.clear();
      }
    }
    if (!line.empty()) REXLOG_INFO("[wwe13-announce] {}: {}", l ? "commentators" : "ring announcer", line);
    REXLOG_INFO("[wwe13-announce] {} names for the {} ({} entries)", g_names[l].size(),
                l ? "commentators" : "ring announcer", g_lists[l].size());
  }
  return !g_names[0].empty();
}

// The name as at most four recorded parts, longest first; empty if a word has none.
std::vector<uint32_t> Parts(const std::map<std::string, uint32_t>& names, const std::string& name) {
  std::vector<std::string> words;
  std::string w;
  for (char ch : name + " ") {
    if (ch == '(') break;  // ("Ric Flair (Retro)")
    if (ch != ' ' && ch != '-') { w += ch; continue; }
    if (const std::string p = Plain(w); !p.empty()) words.push_back(p);
    w.clear();
  }
  while (words.size() > 1 && (words.back() == "RETRO" || words.back().find_first_not_of("0123456789") == std::string::npos))
    words.pop_back();
  std::vector<uint32_t> out;
  for (size_t i = 0; i < words.size();) {
    size_t used = 0;
    for (size_t n = words.size() - i; n > 0 && !used; --n) {
      std::string joined;
      for (size_t k = 0; k < n; ++k) joined += words[i + k];
      if (const auto it = names.find(joined); it != names.end()) out.push_back(it->second), used = n;
    }
    if (!used) return {};
    i += used;
  }
  if (out.size() > 4) out.clear();
  return out;
}

// The recorded parts for a mod wrestler (empty: not one, or he has his own line, or the name is not recorded).
std::vector<uint32_t> NameKeys(PPCContext& ctx, uint8_t* base, uint32_t id) {
  std::string full, brief;
  if (!On() || !wwe13_mod_superstar_name(id, &full, &brief)) return {};
  const uint32_t data = AnnouncerData(base);
  std::lock_guard<std::mutex> hold(g_lock);
  static std::map<uint32_t, std::vector<uint32_t>> known;
  if (const auto it = known.find(id); it != known.end()) return it->second;
  if (!data || !HaveNames(ctx, base)) {
    static int said = 0;
    if (said++ < 5) REXLOG_INFO("[wwe13-announce] {} ({}): the names are not loaded (announcer data {:08x})", id, full, data);
    return {};
  }
  const auto sound = [&](uint32_t key, uint32_t table) {
    PPCContext c = ctx;
    c.r3.u64 = data, c.r4.u64 = key, c.r5.u64 = table;
    sub_829C81A0(c, base);
    return c.r3.u32;
  };
  std::vector<uint32_t> keys;
  if (sound(id, 0) != 0) {
    REXLOG_INFO("[wwe13-announce] {} ({}) has a line of his own in the game", id, full);
  } else {
    keys = Parts(g_names[0], full);
    if (keys.empty()) keys = Parts(g_names[0], brief);
    std::string what;
    for (uint32_t k : keys) what += fmt::format(" {}{}", k, sound(k, 1) ? "" : " (no sound)");
    REXLOG_INFO("[wwe13-announce] {} ({}, {}): {}{}", id, full, brief, keys.empty() ? "no recorded name fits" : "parts", what);
  }
  known[id] = keys;
  return keys;
}

// The commentators' name for a mod wrestler: the whole name, else the last word, else the short name; -1: none.
int CommentaryKey(PPCContext& ctx, uint8_t* base, uint32_t id) {
  std::string full, brief;
  if (!On() || !wwe13_mod_superstar_name(id, &full, &brief)) return -1;
  std::lock_guard<std::mutex> hold(g_lock);
  static std::map<uint32_t, int> known;
  if (const auto it = known.find(id); it != known.end()) return it->second;
  if (!HaveNames(ctx, base)) return -1;
  int key = -1;
  const size_t space = full.find_last_of(' ');
  for (const std::string& n : {full, space == std::string::npos ? full : full.substr(space + 1), brief}) {
    const std::vector<uint32_t> p = Parts(g_names[1], n);
    if (p.size() == 1) { key = int(p[0]); break; }
  }
  REXLOG_INFO("[wwe13-announce] {} ({}): commentators' name {}", id, full, key);
  return known[id] = key;
}

void CommentaryId(PPCContext& ctx, uint8_t* base, uint32_t wrestler) {
  const uint32_t id = ctx.r3.u32;  // (the superstar's own id came back: the commentators know no such name)
  if (id < 100 || id >= 500 || !wrestler) return;
  if (const int key = CommentaryKey(ctx, base, id); key >= 0) ctx.r3.u64 = uint64_t(1000 + key);
}

void PutNames(uint8_t* base, uint32_t block, const std::vector<uint32_t>& keys) {
  PPC_STORE_U32(block + 4, 0);  // (no hometown: the copied record's is another wrestler's)
  PPC_STORE_U32(block + 8, uint32_t(keys.size()));
  for (size_t i = 0; i < keys.size(); ++i) PPC_STORE_U32(block + 12 + uint32_t(i) * 4, keys[i]);
}
}  // namespace

// The lists' object has read its file (r3): the two lists are copied, whoever loaded them.
extern "C" PPC_FUNC(__imp__sub_8283A910);
extern "C" PPC_FUNC(sub_8283A910) {
  const uint32_t o = ctx.r3.u32;
  __imp__sub_8283A910(ctx, base);
  if (!On()) return;
  std::lock_guard<std::mutex> hold(g_lock);
  if (!g_lists[0].empty()) return;
  for (int l = 0; l < 2; ++l) {
    const uint32_t n = l ? 5 : 18, data = PPC_LOAD_U32(o + 124 + n * 4), count = PPC_LOAD_U16(o + 200 + n * 2);
    if (!data || count > 5000) continue;
    for (uint32_t i = 0; i < count; ++i) g_lists[l].push_back({PPC_LOAD_U16(data + i * 6), PPC_LOAD_U16(data + i * 6 + 2)});
  }
}

// Every update of the character select screen (roster_mods.cpp, mods on; the game's UI thread).
void wwe13_announce_load(PPCContext& ctx, uint8_t* base) {
  static uint32_t object = 0;
  static int tries = 0, waited = 0, loaded = 0;
  if (!On()) return;
  if (object) {
    if (PPC_LOAD_U32(object + 16) == 0 && ++waited < 1800) return;  // (+16: loaded)
    if (PPC_LOAD_U32(object + 16) != 0) {
      if (++loaded < 30) return;  // (the loader still makes one call on the object after setting +16)
      PPCContext c = ctx;
      c.r3.u64 = object, c.r4.u64 = 1;
      const uint32_t fn = PPC_LOAD_U32(PPC_LOAD_U32(object));
      PPCContext& ctx = c;
      REX_CALL_INDIRECT_FUNC(fn);  // (delete)
    }
    object = 0;
    std::lock_guard<std::mutex> hold(g_lock);
    REXLOG_INFO("[wwe13-announce] name lists read: {} and {} entries", g_lists[0].size(), g_lists[1].size());
    return;
  }
  {
    std::lock_guard<std::mutex> hold(g_lock);
    if (!g_lists[0].empty() || tries >= 2) return;
  }
  ++tries, waited = loaded = 0;
  PPCContext c = ctx;
  c.r3.u64 = 240;
  sub_821F0000(c, base);
  const uint32_t mem = c.r3.u32;
  if (!mem) return;
  c = ctx;
  c.r3.u64 = mem, c.r4.u64 = 0x820023B4u, c.r5.u64 = 0;  // "/ENEX/LSD"
  sub_8283A5A0(c, base);
  object = mem;
}

// The id the commentators know a wrestler by.
extern "C" PPC_FUNC(__imp__sub_829D3900);
extern "C" PPC_FUNC(sub_829D3900) {
  const uint32_t w = ctx.r3.u32;
  __imp__sub_829D3900(ctx, base);
  CommentaryId(ctx, base, w);
}
extern "C" PPC_FUNC(__imp__sub_829D39F0);
extern "C" PPC_FUNC(sub_829D39F0) {
  const uint32_t w = ctx.r3.u32;
  __imp__sub_829D39F0(ctx, base);
  CommentaryId(ctx, base, w);
}

// A game superstar enters: (announcement, id, slot, ...)
extern "C" PPC_FUNC(__imp__sub_829C35D0);
extern "C" PPC_FUNC(sub_829C35D0) {
  const uint32_t a = ctx.r3.u32, id = ctx.r4.u32, before = PPC_LOAD_U32(a + 24);
  const std::vector<uint32_t> keys = NameKeys(ctx, base, id);
  __imp__sub_829C35D0(ctx, base);
  if (keys.empty() || !(before == 5 || before <= 1)) return;
  const uint32_t n = before == 5 ? 0 : before + 1;  // (first, second or third wrestler)
  PPC_STORE_U32(a + 56 + n * 4, 1);
  PutNames(base, a + 1568 + n * 32, keys);
}

// He won: (announcement, id, slot)
extern "C" PPC_FUNC(__imp__sub_829C3AA8);
extern "C" PPC_FUNC(sub_829C3AA8) {
  const uint32_t a = ctx.r3.u32, id = ctx.r4.u32, before = PPC_LOAD_U32(a + 24);
  const std::vector<uint32_t> keys = NameKeys(ctx, base, id);
  __imp__sub_829C3AA8(ctx, base);
  if (keys.empty() || before > 1) return;
  PPC_STORE_U32(a + 28, 2);
  PutNames(base, a + 1664, keys);
}
