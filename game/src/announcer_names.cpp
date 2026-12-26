// The ring announcer's names for mod wrestlers. Hand-written; not generated.
//
// The announcer has whole lines for the game's own superstars only. A created superstar is announced with up to four
// recorded name parts the player picks from a list (Create a Superstar; sub_8309FAA8 fills it from the announcer data's
// table at +156 / +160: 12 bytes, name key, label text id, sound). sub_829C3680 (a created wrestler enters) and
// sub_829C3AE0 (he won) put them into the announcement; sub_829C35D0 / sub_829C3AA8 do the same for a game superstar and
// only store his id. For a mod wrestler without a line of his own, the parts whose labels make up his name are looked up
// and put in as for a created one. Nothing is stored in the save. WWE13_ANNOUNCE_MODS=0: off.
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

extern "C" PPC_FUNC(sub_829C81A0);  // (announcer data, id, table) -> sound or 0; table 0: whole superstar lines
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

// label -> name key, read once the announcer data is there
const std::map<std::string, uint32_t>& Names(PPCContext& ctx, uint8_t* base, uint32_t data) {
  static std::map<std::string, uint32_t> names;
  if (!names.empty()) return names;
  const uint32_t table = PPC_LOAD_U32(data + 156), count = PPC_LOAD_U32(data + 160);
  if (!table || count == 0 || count > 20000) return names;
  std::string line;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t key = PPC_LOAD_U32(table + i * 12), label = PPC_LOAD_U32(table + i * 12 + 4);
    if (!label || key >= 0xFFFF) continue;
    const std::string text = LabelText(ctx, base, label), plain = Plain(text);
    if (plain.empty()) continue;
    names.emplace(plain, key);
    line += (line.empty() ? "" : ", ") + text;
    if (line.size() > 900) {
      REXLOG_INFO("[wwe13-announce] names: {}", line);
      line.clear();
    }
  }
  if (!line.empty()) REXLOG_INFO("[wwe13-announce] names: {}", line);
  REXLOG_INFO("[wwe13-announce] the announcer has {} names ({} entries)", names.size(), count);
  return names;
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
  if (!data) return {};
  static std::mutex lock;
  std::lock_guard<std::mutex> hold(lock);
  static std::map<uint32_t, std::vector<uint32_t>> known;
  if (const auto it = known.find(id); it != known.end()) return it->second;
  const auto& names = Names(ctx, base, data);
  if (names.empty()) return {};  // (not loaded yet: asked again next time)
  PPCContext c = ctx;
  c.r3.u64 = data, c.r4.u64 = id, c.r5.u64 = 0;
  sub_829C81A0(c, base);
  std::vector<uint32_t> keys;
  if (c.r3.u32 != 0) {
    REXLOG_INFO("[wwe13-announce] {} ({}) has a line of his own in the game", id, full);
  } else {
    keys = Parts(names, full);
    bool from_short = false;
    if (keys.empty()) keys = Parts(names, brief), from_short = true;
    if (keys.empty())
      REXLOG_INFO("[wwe13-announce] {} ({}, {}): no recorded name fits", id, full, brief);
    else
      REXLOG_INFO("[wwe13-announce] {} ({}): announced with {} recorded part(s){}", id, full, keys.size(),
                     from_short ? " (short name)" : "");
  }
  known[id] = keys;
  return keys;
}

void PutNames(uint8_t* base, uint32_t block, const std::vector<uint32_t>& keys) {
  PPC_STORE_U32(block + 4, 0);  // (no hometown: the copied record's is another wrestler's)
  PPC_STORE_U32(block + 8, uint32_t(keys.size()));
  for (size_t i = 0; i < keys.size(); ++i) PPC_STORE_U32(block + 12 + uint32_t(i) * 4, keys[i]);
}
}  // namespace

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
