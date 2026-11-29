// WWE '13 port (not in 2K14): shaders the reader cannot find in 2K14's table.
//
// The binder finds a draw's programs by the XXH3 of the guest microcode (fx_registry.h kHashes, made from 2K14's shaders). WWE '13 links
// the same engine, and many programs are byte-identical (the ring, ropes, background and shadow ones), but the wrestler (yCh_*) and crowd
// (yAudience* / yAudDefault*) programs differ, so those draws are counted as "missing a shader" and left out.
//
// Two dev switches, both empty by default (nothing changes then):
//  - wwe13_k14_shader_dump_dir (w13_shader_dump.h, the reader): each guest program's microcode, for tools/k14port/shader_match.py.
//  - wwe13_k14_shader_alias: a TSV file, one "<hash hex><TAB><variant name>" per line ('#' starts a comment). A hash 2K14's table does
//    not know is looked up here; the name must be one of fx_registry.h kVariants (e.g. yCh_skin_skinned_vertex).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>

#include <rex/cvar.h>
#include <rex/logging.h>

#include "../renderer/shaders/spv/fx_registry.h"

REXCVAR_DECLARE(std::string, wwe13_k14_shader_alias);

namespace rdr_adapter::w13_shader_alias {

inline int VariantIndexByName(const std::string& name) {
  for (size_t i = 0; i < std::size(rdr::fx::kVariants); ++i) {
    if (rdr::fx::kVariants[i].name && name == rdr::fx::kVariants[i].name) return int(i);
  }
  return -1;
}

// The alias table, read once (the first lookup) from wwe13_k14_shader_alias.
inline const std::unordered_map<uint64_t, int>& Table() {
  static const std::unordered_map<uint64_t, int> table = [] {
    std::unordered_map<uint64_t, int> t;
    const std::string path = REXCVAR_GET(wwe13_k14_shader_alias);
    if (path.empty()) return t;
    std::ifstream in(path);
    if (!in) {
      REXLOG_WARN("[rdr][w13-alias] could not open {}", path);
      return t;
    }
    std::string line;
    [[maybe_unused]] uint32_t rows = 0, bad = 0;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) { ++bad; continue; }
      const uint64_t hash = std::strtoull(line.substr(0, tab).c_str(), nullptr, 16);
      std::string name = line.substr(tab + 1);
      if (const size_t end = name.find('\t'); end != std::string::npos) name.resize(end);   // (later columns: the tool's notes)
      const int v = VariantIndexByName(name);
      if (!hash || v < 0) {
        ++bad;
        REXLOG_WARN("[rdr][w13-alias] row left out: {}", line);
        continue;
      }
      t[hash] = v;
      ++rows;
    }
    REXLOG_INFO("[rdr][w13-alias] {} aliases read from {} ({} rows left out)", rows, path, bad);
    return t;
  }();
  return table;
}

// The variant for a hash 2K14's table does not know, or -1.
inline int Lookup(uint64_t hash) {
  const auto& t = Table();
  if (t.empty()) return -1;
  const auto it = t.find(hash);
  return it != t.end() ? it->second : -1;
}

}  // namespace rdr_adapter::w13_shader_alias
