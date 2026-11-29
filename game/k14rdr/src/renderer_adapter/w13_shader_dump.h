// WWE '13 port (not in 2K14): with wwe13_k14_shader_dump_dir set (a folder; empty = off), the original microcode of each guest program the
// adapter reader meets is written there once, as <hash>.vs / <hash>.ps (big-endian dwords, as in guest memory; the hash is the reader's
// XXH3, the key of 2K14's shader table). tools/k14port/shader_match.py reads them and proposes aliases (w13_shader_alias.h).
// The files come from the game: keep them local, never commit them.
#pragma once
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_set>

#include <rex/cvar.h>

REXCVAR_DECLARE(std::string, wwe13_k14_shader_dump_dir);

namespace rdr_adapter::w13_shader_alias {

// Called where the reader first meets a program (a new table entry).
inline void Dump(uint64_t hash, bool pixel, const uint8_t* bytes, uint32_t size) {
  static const std::string dir = REXCVAR_GET(wwe13_k14_shader_dump_dir);
  if (dir.empty() || !bytes || !size) return;
  static std::mutex mu;
  static std::unordered_set<uint64_t> done;
  static bool made = false;
  std::lock_guard lock(mu);
  if (!done.insert(hash ^ (pixel ? 1ull : 0ull) << 63).second) return;
  std::error_code ec;
  if (!made) made = true, std::filesystem::create_directories(dir, ec);
  char name[40];
  std::snprintf(name, sizeof(name), "%016llX.%s", static_cast<unsigned long long>(hash), pixel ? "ps" : "vs");
  std::ofstream out(std::filesystem::path(dir) / name, std::ios::binary);
  if (out) out.write(reinterpret_cast<const char*>(bytes), size);
}

}  // namespace rdr_adapter::w13_shader_alias
