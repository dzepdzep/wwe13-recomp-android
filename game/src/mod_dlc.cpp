// The mods' moves in the move tables of the downloadable content.
//
// A WWE '13 DLC brings whole copies of the move tables: the game loads dlc1:\pac\m3_dlc03.pac (MDAT/PRM, the move
// database) and misc_dlc03.pac (MOVS/WAZE, the move records) instead of its own m3.pac / misc.pac, and so instead of the
// mods'. A mod's new moves then had no rows: the wrestlers' motion players kept an empty database row (+628.., +672 = 0)
// and a grapple under a new id never ended (test23, 2026-12-28: both stood in the last frame of 42062, with the
// 1116928-byte DLC database loaded, not the mod's 1120768-byte one).
//
// The launcher's merge (k14port --merge, modmerge.cpp) therefore merges the mods into the DLC's copies as well and leaves
// the result in mods_merged/dlcdata/*.bin. When the game loads exactly the data such a file was made from (same size and
// hash), the merged data takes its place. The same for the game's own database when the merged one is too large for its buffer. The DLC's own files stay as they are (their sizes are also kept in the DLC's
// catalogs, which would have to match). WWE13_MOD_DLC_DATA=0: off.
//
// The third such copy is menu\mvMot_dlc0N.pac (MTDA/WAZA: the move-set editor's preview scripts by move id). A move without
// a script shows an empty ring there (test28, the Hardys' grapples).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <rex/logging.h>
#include <rex/ppc/context.h>
#include <rex/system/kernel_state.h>
#include "rex_compat.h"

namespace {

enum Kind : uint32_t { kPrm = 0, kWaze = 1, kWaza = 2 };
constexpr const char* kKindName[] = {"move database", "move records", "preview scripts"};

struct DlcData {
  std::string path;
  uint32_t kind, own_size, size;
  uint64_t hash;
};
constexpr size_t kHead = 24;  // "W13D", u32 kind, own size, merged size, u64 FNV-1a of the DLC's own data

uint32_t Le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }

std::vector<DlcData> FindAll() {
  std::vector<DlcData> all;
  const char* off = std::getenv("WWE13_MOD_DLC_DATA");
  const char* overlays = std::getenv("REX_MOD_OVERLAYS");
  if ((off && *off == '0') || !overlays) return all;
  std::string rest(overlays);
  for (size_t at = 0; at <= rest.size();) {
    size_t sep = rest.find(';', at);
    if (sep == std::string::npos) sep = rest.size();
    const std::filesystem::path dir = std::filesystem::path(rest.substr(at, sep - at)) / "dlcdata";
    at = sep + 1;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
      if (it->path().extension() != ".bin") continue;
      uint8_t h[kHead];
      FILE* f = std::fopen(it->path().string().c_str(), "rb");
      if (!f) continue;
      const bool ok = std::fread(h, 1, kHead, f) == kHead && !std::memcmp(h, "W13D", 4);
      std::fclose(f);
      if (!ok) continue;
      all.push_back({it->path().string(), Le32(h + 4), Le32(h + 8), Le32(h + 12), Le32(h + 16) | uint64_t(Le32(h + 20)) << 32});
      REXLOG_INFO("[wwe13-dlc] {}: {} bytes for the DLC's {}", all.back().path, all.back().size, all.back().own_size);
    }
  }
  return all;
}

// The merged data for what the game is loading (size bytes at data); empty: none.
std::vector<uint8_t> MergedFor(uint8_t* base, uint32_t kind, uint32_t data, uint32_t size) {
  static const std::vector<DlcData> all = FindAll();
  std::vector<uint8_t> out;
  if (!data) return out;
  bool any = false;
  for (const DlcData& d : all) {
    if (d.kind != kind) continue;
    any = true;
    if (kind == kPrm ? size != d.own_size : size < d.own_size) continue;
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < d.own_size; ++i) h = (h ^ base[data + i]) * 0x100000001b3ull;
    if (h != d.hash) continue;
    FILE* f = std::fopen(d.path.c_str(), "rb");
    if (!f) continue;
    out.resize(d.size);
    const bool ok = std::fseek(f, long(kHead), SEEK_SET) == 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
    std::fclose(f);
    if (ok) return out;
    out.clear();
  }
  if (any)
    REXLOG_INFO("[wwe13-dlc] the {} being loaded ({} bytes) is none of the DLC copies the mods were merged into",
                kKindName[kind], size);
  return out;
}

}  // namespace

// The move database (sub_821FA640, hooked in heap_diag.cpp: obj, data, size) is read into a buffer of 0x120000 bytes
// (sub_821FAB58, obj + 52) and unpacked from there; it frees that buffer at its end and keeps nothing of the data. So a
// database with many mod moves (WWE 2K14's), larger than the buffer, is read from memory of our own instead: *data is
// changed to it, the buffer stays the game's. Returns the size.
uint32_t wwe13_mod_prm(uint8_t* base, uint32_t obj, uint32_t* data, uint32_t size) {
  const std::vector<uint8_t> m = MergedFor(base, kPrm, *data, size);
  if (m.empty()) return size;
  if (PPC_LOAD_U32(obj + 52) != *data || m.size() > 0x120000) {
    static uint32_t own = 0, own_size = 0;  // (kept for the next time: the game loads it before every match)
    if (own_size < m.size()) {
      if (own) REX_KERNEL_MEMORY()->SystemHeapFree(own);
      own_size = (uint32_t(m.size()) + 0xFFFFu) & ~0xFFFFu;
      own = REX_KERNEL_MEMORY()->SystemHeapAlloc(own_size);
      if (!own) own_size = 0;
    }
    if (!own) {
      REXLOG_WARN("[wwe13-dlc] move database: no room for the mods' ({} bytes)", m.size());
      return size;
    }
    *data = own;
  }
  std::memcpy(base + *data, m.data(), m.size());
  REXLOG_INFO("[wwe13-dlc] move database: the game's or DLC's with the mods' moves ({} -> {} bytes at {:08X})", size, m.size(), *data);
  return uint32_t(m.size());
}

// A reader's own copy of what was read: fn(obj, data, size) allocates size bytes (obj + 52) and copies the data there.
static void CopyMerged(PPCContext& ctx, uint8_t* base, uint32_t kind, PPCFunc* fn) {
  const uint32_t obj = ctx.r3.u32, size = ctx.r5.u32;
  const std::vector<uint8_t> m = MergedFor(base, kind, ctx.r4.u32, size);
  if (m.size() <= size) {  // (none; the mods only add to it)
    fn(ctx, base);
    return;
  }
  ctx.r4.u64 = 0x82000000u;  // (copied first and replaced below; the game's image: readable for that many bytes)
  ctx.r5.u64 = m.size();
  fn(ctx, base);
  const uint32_t to = PPC_LOAD_U32(obj + 52);
  if (!to) return;
  std::memcpy(base + to, m.data(), m.size());
  REXLOG_INFO("[wwe13-dlc] {}: the DLC's with the mods' moves ({} -> {} bytes)", kKindName[kind], size, m.size());
}

extern "C" PPC_FUNC(__imp__sub_828DA080);  // MOVS/WAZE
extern "C" PPC_FUNC(sub_828DA080) { CopyMerged(ctx, base, kWaze, __imp__sub_828DA080); }
extern "C" PPC_FUNC(__imp__sub_828F8BC0);  // MTDA/WAZA, the move-set editor's
extern "C" PPC_FUNC(sub_828F8BC0) { CopyMerged(ctx, base, kWaza, __imp__sub_828F8BC0); }
extern "C" PPC_FUNC(__imp__sub_8227AB40);  // MTDA/WAZA, the other menu's reader of the same file
extern "C" PPC_FUNC(sub_8227AB40) { CopyMerged(ctx, base, kWaza, __imp__sub_8227AB40); }
