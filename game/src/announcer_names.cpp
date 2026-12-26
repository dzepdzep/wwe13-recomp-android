// Spoken names for mod wrestlers: ring announcer and commentators. Hand-written; not generated.
//
// Both have lines for the game's own superstars only. For a created superstar the player picks up to four recorded name
// parts for the ring announcer and one name for the commentators (Create a Superstar). The two lists are in the file
// /ENEX/LSD, which only the creation menus load: 19 lists of 6-byte entries (u16 number, u16 label text, u16), list 18 the
// ring announcer's (the entry's place in the list is what the superstar's record holds and what the announcer data knows),
// list 5 the commentators' (the entry's number). It is loaded here once on the character select screen, copied and freed.
// The label texts are not loaded there or in a match either (texts come in sets per game mode, /SDB/<set><language>, a PACH of
// up to 14 banks): the set that has them is read the same way, with the same loader object.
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
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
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
extern "C" PPC_FUNC(sub_82B1DFB8);  // PACH reader: (reader, data, size, 0)
extern "C" PPC_FUNC(sub_82B1DFF8);  // (reader, index) -> the part's id
extern "C" PPC_FUNC(sub_82B1E228);  // (reader, index) -> its unpacked size
extern "C" PPC_FUNC(sub_82B1E5B0);  // (reader, index, name) -> its bytes, unpacked, in a new block
extern "C" PPC_FUNC(sub_82B17970);  // delete(block, 0)
extern "C" PPC_FUNC(sub_82B166B0);  // -> the heap for loaded files
extern "C" PPC_FUNC(sub_82B16960);  // -> the current heap
extern "C" PPC_FUNC(sub_82B173A0);  // sets the current heap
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

struct Entry { uint16_t number, label; };
std::mutex g_lock;
std::vector<Entry> g_lists[2];  // (0: the ring announcer's, 1: the commentators')
std::map<std::string, uint32_t> g_names[2];

std::map<uint32_t, std::string> g_texts;  // (label -> text, only while the names are made)
std::atomic<uint32_t> g_text_object{0};   // (the loader object that reads a text set)

// A text bank: u32 marker, u32 count, count * (u32 offset, u32 length, u32 id), little-endian; offsets from the bank's start.
void ReadBank(const uint8_t* d, uint32_t size, std::map<uint32_t, std::string>& out) {
  const auto u32 = [&](uint32_t at) {
    return uint32_t(d[at]) | uint32_t(d[at + 1]) << 8 | uint32_t(d[at + 2]) << 16 | uint32_t(d[at + 3]) << 24;
  };
  if (size < 8) return;
  const uint32_t count = u32(4);
  if (count > (size - 8) / 12) return;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t off = u32(8 + i * 12), id = u32(8 + i * 12 + 8);
    std::string text;
    for (uint32_t k = off; k < size && d[k] && text.size() < 80; ++k) text += char(d[k]);
    if (!text.empty()) out.emplace(id, text);
  }
}

// A text set was read (the loader's thread): its texts are copied.
void ReadTexts(PPCContext& ctx, uint8_t* base, uint32_t data, uint32_t size) {
  if (size < 8 || std::memcmp(base + data, "PACH", 4) != 0) return;
  PPCContext c = ctx;
  c.r1.u64 = (c.r1.u32 - 512) & ~15u;
  const uint32_t reader = c.r1.u32 + 256;
  const auto call = [&](PPCFunc* fn, uint32_t a, uint32_t b, uint32_t d = 0, uint32_t e = 0) {
    PPCContext k = c;
    k.r3.u64 = a, k.r4.u64 = b, k.r5.u64 = d, k.r6.u64 = e;
    fn(k, base);
    return k.r3.u32;
  };
  const uint32_t heap = call(sub_82B16960, 0, 0);
  call(sub_82B173A0, call(sub_82B166B0, 0, 0), 0);
  call(sub_82B1DFB8, reader, data, size, 0);
  const uint8_t* h = base + data + 4;
  const uint32_t parts = std::min<uint32_t>(uint32_t(h[0]) | uint32_t(h[1]) << 8 | uint32_t(h[2]) << 16 | uint32_t(h[3]) << 24, 32);
  std::map<uint32_t, std::map<uint32_t, std::string>> banks;
  for (uint32_t i = 0; i < parts; ++i) {
    const uint32_t id = call(sub_82B1DFF8, reader, i), bytes = call(sub_82B1E228, reader, i);
    const uint32_t block = bytes ? call(sub_82B1E5B0, reader, i, 0x820023B4u) : 0;
    if (!block) continue;
    ReadBank(base + block, bytes, banks[id]);
    call(sub_82B17970, block, 0);
  }
  call(sub_82B173A0, heap, 0);
  std::lock_guard<std::mutex> hold(g_lock);
  // (the game looks a text up in banks 3 to 13, then in bank 0)
  for (auto& [id, texts] : banks)
    if (id >= 3) g_texts.insert(texts.begin(), texts.end());
  if (banks.count(0)) g_texts.insert(banks[0].begin(), banks[0].end());
}

// How many of the ring announcer's labels have a text by now (g_lock held).
size_t LabelsKnown() {
  size_t n = 0;
  for (const Entry& e : g_lists[0]) n += g_texts.count(e.label);
  return n;
}

// label -> number (g_lock held)
void MakeNames() {
  for (int l = 0; l < 2; ++l) {
    std::string line;
    for (size_t i = 0; i < g_lists[l].size(); ++i) {
      const auto it = g_texts.find(g_lists[l][i].label);
      const std::string plain = it == g_texts.end() ? std::string() : Plain(it->second);
      if (plain.empty()) continue;
      g_names[l].emplace(plain, l == 0 ? uint32_t(i) : g_lists[l][i].number);
      line += (line.empty() ? "" : ", ") + it->second;
      if (line.size() > 900) {
        REXLOG_INFO("[wwe13-announce] {}: {}", l ? "commentators" : "ring announcer", line);
        line.clear();
      }
    }
    if (!line.empty()) REXLOG_INFO("[wwe13-announce] {}: {}", l ? "commentators" : "ring announcer", line);
    REXLOG_INFO("[wwe13-announce] {} names for the {} ({} entries)", g_names[l].size(),
                l ? "commentators" : "ring announcer", g_lists[l].size());
  }
  g_texts.clear();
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
  if (!data || g_names[0].empty()) {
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
int CommentaryKey(uint32_t id) {
  std::string full, brief;
  if (!On() || !wwe13_mod_superstar_name(id, &full, &brief)) return -1;
  std::lock_guard<std::mutex> hold(g_lock);
  static std::map<uint32_t, int> known;
  if (const auto it = known.find(id); it != known.end()) return it->second;
  if (g_names[1].empty()) return -1;
  int key = -1;
  const size_t space = full.find_last_of(' ');
  for (const std::string& n : {full, space == std::string::npos ? full : full.substr(space + 1), brief}) {
    const std::vector<uint32_t> p = Parts(g_names[1], n);
    if (p.size() == 1) { key = int(p[0]); break; }
  }
  REXLOG_INFO("[wwe13-announce] {} ({}): commentators' name {}", id, full, key);
  return known[id] = key;
}

void CommentaryId(PPCContext& ctx, uint32_t wrestler) {
  const uint32_t id = ctx.r3.u32;  // (the superstar's own id came back: the commentators know no such name)
  if (id < 100 || id >= 500 || !wrestler) return;
  if (const int key = CommentaryKey(id); key >= 0) ctx.r3.u64 = uint64_t(1000 + key);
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
  if (o && o == g_text_object.load()) {  // (r4, r5: the file's bytes)
    ReadTexts(ctx, base, ctx.r4.u32, ctx.r5.u32);
    ctx.r3.u64 = 0;
    return;
  }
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

// Every update of the character select screen (roster_mods.cpp, mods on; the game's UI thread): the lists, then the text sets
// until one has the labels. Each file is asked for once.
void wwe13_announce_load(PPCContext& ctx, uint8_t* base) {
  // (the game's text sets: 5 is the creation menus', the others in case it is not there)
  static const uint8_t kSets[] = {5, 7, 4, 9, 12, 11, 13, 0, 3, 6, 2};
  static uint32_t object = 0;
  static int waited = 0, loaded = 0;
  static size_t step = 0;  // (0: the lists, n: text set n - 1)
  static bool done = false;
  if (done || !On()) return;
  if (object) {
    if (PPC_LOAD_U32(object + 16) == 0) {  // (+16: loaded)
      if (++waited < 1800) return;
      REXLOG_INFO("[wwe13-announce] file {} did not load; names stay off", step);
      done = true;  // (the object may still be in use: left alone)
      return;
    }
    if (++loaded < 30) return;  // (the loader still makes one call on the object after setting +16)
    g_text_object.store(0);
    {
      PPCContext c = ctx;
      c.r3.u64 = object, c.r4.u64 = 1;
      const uint32_t fn = PPC_LOAD_U32(PPC_LOAD_U32(object));
      PPCContext& ctx = c;
      REX_CALL_INDIRECT_FUNC(fn);  // (delete)
    }
    object = 0;
    std::lock_guard<std::mutex> hold(g_lock);
    if (step == 0) {
      REXLOG_INFO("[wwe13-announce] name lists read: {} and {} entries", g_lists[0].size(), g_lists[1].size());
    } else {
      const size_t known = LabelsKnown();
      REXLOG_INFO("[wwe13-announce] text set {}: {} texts so far, {} of {} labels", kSets[step - 1], g_texts.size(), known,
                  g_lists[0].size());
      if (known * 2 >= g_lists[0].size()) MakeNames(), done = true;
    }
    ++step;
    if (step > std::size(kSets) && !done) MakeNames(), done = true;  // (with what there is)
    if (g_lists[0].empty()) done = true;
    return;
  }
  if (step == 0) {
    std::lock_guard<std::mutex> hold(g_lock);
    if (!g_lists[0].empty()) step = 1;  // (a creation menu loaded them already)
  }
  waited = loaded = 0;
  PPCContext c = ctx;
  c.r3.u64 = 240;
  sub_821F0000(c, base);
  const uint32_t mem = c.r3.u32;
  if (!mem) return;
  c = ctx;
  uint32_t path = 0x820023B4u;  // "/ENEX/LSD"
  if (step > 0) {
    const uint32_t lang = PPC_LOAD_U32(0x835C5D7Cu);
    char name[16];
    std::snprintf(name, sizeof(name), "/SDB/%02u%02u", unsigned(kSets[step - 1]), lang ? unsigned(PPC_LOAD_U32(lang) % 100) : 0u);
    c.r1.u64 = (c.r1.u32 - 512) & ~15u;
    path = c.r1.u32 + 256;
    for (uint32_t i = 0; i < sizeof(name); ++i) PPC_STORE_U8(path + i, uint8_t(name[i]));
    g_text_object.store(mem);
  }
  c.r3.u64 = mem, c.r4.u64 = path, c.r5.u64 = 0;
  sub_8283A5A0(c, base);
  object = mem;
}

// The id the commentators know a wrestler by.
extern "C" PPC_FUNC(__imp__sub_829D3900);
extern "C" PPC_FUNC(sub_829D3900) {
  const uint32_t w = ctx.r3.u32;
  __imp__sub_829D3900(ctx, base);
  CommentaryId(ctx, w);
}
extern "C" PPC_FUNC(__imp__sub_829D39F0);
extern "C" PPC_FUNC(sub_829D39F0) {
  const uint32_t w = ctx.r3.u32;
  __imp__sub_829D39F0(ctx, base);
  CommentaryId(ctx, w);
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
