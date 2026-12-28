// WWE '13 port (not in 2K14): shaders the reader cannot find in 2K14's table.
//
// The binder finds a draw's programs by the XXH3 of the guest microcode (fx_registry.h kHashes, made from 2K14's shaders). WWE '13 links
// the same engine, and many programs are byte-identical (the ring, ropes, background and shadow ones), but the wrestler (yCh_*) and crowd
// (yAudience* / yAudDefault*) programs differ, so those draws are counted as "missing a shader" and left out.
//
// Two dev switches, both empty by default (nothing changes then):
//  - wwe13_k14_shader_dump_dir (w13_shader_dump.h, the reader): each guest program's microcode, for tools/k14port/shader_match.py.
//  - wwe13_k14_shader_alias: a TSV file, one "<hash hex><TAB><variant name>" per line ('#' starts a comment). A hash 2K14's table does
//    not know is looked up here; the name must be one of fx_registry.h kVariants (e.g. yCh_skin_skinned_vertex). Empty (the default):
//    the table built into the game (tools/k14port/w13_shader_alias.tsv, as a string by CMakeLists.txt: WWE13_K14_ALIAS_BUILTIN). "-": none.
// A wrestler pixel program in neither table is matched while the game runs (LearnPixel; wwe13_k14_shader_match, on by default).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>

#include "../renderer/shaders/spv/fx_registry.h"
#include "w13_shader_match.h"

REXCVAR_DECLARE(std::string, wwe13_k14_shader_alias);
REXCVAR_DECLARE(bool, wwe13_k14_shader_match);

namespace rdr_adapter::w13_shader_alias {

inline int VariantIndexByName(const std::string& name) {
  for (size_t i = 0; i < std::size(rdr::fx::kVariants); ++i) {
    if (rdr::fx::kVariants[i].name && name == rdr::fx::kVariants[i].name) return int(i);
  }
  return -1;
}

// The alias table, read once (the first lookup) from wwe13_k14_shader_alias.
// A later column "zero=<first>-<last>" (vertex float registers) makes those registers read as 0 for the program's draws: for a WWE '13
// program that never reads them while the 2K14 variant does (the 2D quads aliased to yRect_*: 2K14's fUseProjMatrix / matProj c28-c32,
// left over from the 3D scene in a match, placed the HUD off the screen). The reader adds them as literal constants (reader.h PushBanks).
struct ZeroRange {
  uint16_t first = 0, last = 0;
};
struct Tables {
  std::unordered_map<uint64_t, int> variant;
  std::unordered_map<uint64_t, ZeroRange> zero;
};
inline const Tables& AllTables() {
  static const Tables tables = [] {
    Tables t;
    std::string path = REXCVAR_GET(wwe13_k14_shader_alias);
    if (path == "-") return t;
    std::ifstream file;
    std::istringstream builtin;
    std::istream* src = &file;
    if (path.empty()) {
#if defined(WWE13_K14_ALIAS_BUILTIN)
      builtin.str(
#include "w13_shader_alias_builtin.inc"
      );
      src = &builtin;
      path = "the built-in table";
#else
      return t;
#endif
    } else {
      file.open(path);
      if (!file) {
        REXLOG_WARN("[rdr][w13-alias] could not open {}", path);
        return t;
      }
    }
    std::istream& in = *src;
    std::string line;
    [[maybe_unused]] uint32_t rows = 0, bad = 0, zero_rows = 0;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) { ++bad; continue; }
      const uint64_t hash = std::strtoull(line.substr(0, tab).c_str(), nullptr, 16);
      std::string name = line.substr(tab + 1);
      std::string rest;
      if (const size_t end = name.find('\t'); end != std::string::npos) {
        rest = name.substr(end + 1);   // (later columns: the tool's notes, or zero=<first>-<last>)
        name.resize(end);
      }
      const int v = VariantIndexByName(name);
      if (!hash || v < 0) {
        ++bad;
        REXLOG_WARN("[rdr][w13-alias] row left out: {}", line);
        continue;
      }
      t.variant[hash] = v;
      ++rows;
      if (const size_t z = rest.find("zero="); z != std::string::npos) {
        unsigned first = 0, last = 0;
        if (std::sscanf(rest.c_str() + z + 5, "%u-%u", &first, &last) == 2 && first <= last && last < 256) {
          t.zero[hash] = ZeroRange{uint16_t(first), uint16_t(last)};
          ++zero_rows;
        } else {
          REXLOG_WARN("[rdr][w13-alias] bad zero= column ignored: {}", line);
        }
      }
    }
    REXLOG_INFO("[rdr][w13-alias] {} aliases read from {} ({} rows left out, {} with zeroed registers)", rows, path, bad, zero_rows);
    return t;
  }();
  return tables;
}
inline const std::unordered_map<uint64_t, int>& Table() { return AllTables().variant; }

inline w13_shader_match::Found& Matched() {
  static w13_shader_match::Found found;
  return found;
}

// The variant for a hash 2K14's table does not know, or -1: the alias table first, then what LearnPixel matched in this run.
inline int Lookup(uint64_t hash) {
  const auto& t = Table();
  if (const auto it = t.find(hash); it != t.end()) return it->second;
  const int matched = Matched().Lookup(hash);
  return matched >= 0 ? matched : -1;
}

// The reader's first look at a pixel program (it calls this before any draw with it is handed to the binder, so the binder never sees the
// hash unmatched): a wrestler program nobody knows gets the closest 2K14 variant (w13_shader_match.h). One log line per program, also when
// nothing fits: that line is what a report of an invisible wrestler needs.
inline void LearnPixel(uint64_t hash, const uint8_t* bytes, uint32_t size) {
  const auto* last = std::end(rdr::fx::kHashes);
  const auto* it = std::lower_bound(std::begin(rdr::fx::kHashes), last, hash, [](const rdr::fx::HashEntry& e, uint64_t v) { return e.hash < v; });
  if (it != last && it->hash == hash) return;
  static const bool on = REXCVAR_GET(wwe13_k14_shader_match);
  if (!on || Table().count(hash)) return;
  static std::mutex mu;
  std::lock_guard lock(mu);
  if (Matched().Lookup(hash) != -2) return;
  static const w13_shader_match::Matcher matcher;
  const w13_shader_match::Match m = matcher.Find(bytes, size);
  if (!Matched().Add(hash, m.variant)) return;
  const char* name = m.nearest >= 0 ? rdr::fx::kVariants[m.nearest].name : "none";
  if (m.variant >= 0) REXLOG_INFO("[rdr][w13-alias] pixel program {:016X} is in no table: drawn with {} (match {:.3f})", hash, name, m.score);
  else REXLOG_WARN("[rdr][w13-alias] pixel program {:016X} is in no table and has no match: its draws are left out (nearest {} {:.3f})", hash, name, m.score);
}

// The texture slots a variant samples that WWE '13 never fills for it (w13_shader_match.h AbsentSlots), one bit per slot.
inline uint32_t AbsentSlotsOf(int variant) {
  static const std::vector<uint32_t> slots = [] {
    std::vector<uint32_t> s;
    for (const rdr::fx::Variant& v : rdr::fx::kVariants) s.push_back(v.name ? w13_shader_match::AbsentSlots(v.name) : 0u);
    return s;
  }();
  return variant >= 0 && size_t(variant) < slots.size() ? slots[size_t(variant)] : 0u;
}

// The vertex float registers that read as 0 for this program (zero= column), or null.
inline const ZeroRange* ZeroRegisters(uint64_t hash) {
  const auto& z = AllTables().zero;
  if (z.empty()) return nullptr;
  const auto it = z.find(hash);
  return it != z.end() ? &it->second : nullptr;
}

}  // namespace rdr_adapter::w13_shader_alias
