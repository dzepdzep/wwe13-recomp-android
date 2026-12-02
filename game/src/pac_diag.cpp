// wwe13 - pac part guard: the game unpacks a .pac part (byte-pair compressed) into a buffer its caller sized, without
// checking that the part fits (sub_82B1E360: pac, dest, dest size, part index, entry name). A part bigger than the
// buffer overwrote the stack and crashed (a merged DLC chEtc). Such a part is now named in the log and skipped (the
// call reports failure, as for a missing part) instead of crashing the game.
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <rex/logging.h>
#include <rex/ppc/context.h>
#include "rex_compat.h"

extern "C" PPC_FUNC(__imp__sub_82B1E360);
extern "C" PPC_FUNC(__imp__sub_82B1E228);
void wwe13_ps_prompts_part(uint8_t* base, uint32_t dest, uint32_t size);  // ps_prompts.cpp
extern "C" PPC_FUNC(sub_82B1E360) {
  const uint32_t dest = ctx.r4.u32;
  const uint32_t pac = ctx.r3.u32, dest_size = ctx.r5.u32, index = ctx.r6.u32, name = ctx.r7.u32;
  if (pac && dest_size && index != 0xFFFFFFFFu) {
    PPCContext c = ctx;
    c.r3.u64 = pac;
    c.r4.u64 = index;
    __imp__sub_82B1E228(c, base);  // (the part's unpacked size)
    const uint32_t size = c.r3.u32;
    if (size > dest_size) {
      static std::vector<uint64_t> said;
      const uint64_t key = (uint64_t(name) << 32) | index;
      bool seen = false;
      for (uint64_t k : said) seen |= k == key;
      if (!seen && said.size() < 200) {
        said.push_back(key);
        std::string n;
        for (uint32_t i = 0; name && i < 16; ++i) {
          const char ch = char(PPC_LOAD_U8(name + i));
          if (!ch) break;
          n += ch;
        }
        REXLOG_WARN("[wwe13-pac] part {} of '{}' unpacks to {} bytes, its buffer holds {}: skipped (caller {:08x})",
                    index, n, size, dest_size, uint32_t(ctx.lr));
      }
      ctx.r3.u64 = 0;
      return;
    }
  }
  __imp__sub_82B1E360(ctx, base);
  if (pac && dest && ctx.r3.u32 && index != 0xFFFFFFFFu) {  // PlayStation icons on stored parts too
    PPCContext c = ctx;
    c.r3.u64 = pac;
    c.r4.u64 = index;
    __imp__sub_82B1E228(c, base);
    wwe13_ps_prompts_part(base, dest, c.r3.u32);
  }
}

// Model texture-slot guard: sub_82AC00B0(model, mesh, slot, texture) puts a texture into slot `slot` of mesh `mesh`,
// through the model's per-mesh slot tables (model+468: 24-byte records, +4 the mesh's slot array; model+472: per-mesh
// arrays of 8-byte records). A mesh whose shader the game could not find gets no slot array (0), and the loader wrote
// through it (crash at guest 0; Randy Savage from WWE 2K14, see the shader fallback below). Such a call now skips only
// the slot write (slot -1, the game's own "out of range" path) and still runs the rest; the mesh is named in the log.
extern "C" PPC_FUNC(__imp__sub_82AC00B0);
extern "C" PPC_FUNC(sub_82AC00B0) {
  const uint32_t model = ctx.r3.u32;
  const int32_t mesh = ctx.r4.s32, slot = ctx.r5.s32;
  if (model && mesh >= 0 && slot >= 0 && mesh < int32_t(PPC_LOAD_U32(model + 356))) {
    const uint32_t t468 = PPC_LOAD_U32(model + 468), t472 = PPC_LOAD_U32(model + 472);
    const uint32_t a = t468 ? PPC_LOAD_U32(t468 + uint32_t(mesh) * 24 + 4) : 0;
    const uint32_t b = t472 ? PPC_LOAD_U32(t472 + uint32_t(mesh) * 4) : 0;
    if (!a || !b) {
      static int said = 0;
      if (said < 40) {
        ++said;
        const uint32_t descs = PPC_LOAD_U32(model + 808);
        const uint32_t n = descs ? PPC_LOAD_U32(descs + uint32_t(mesh) * 184 + 124 + 24) : 0xFFFFFFFFu;
        REXLOG_WARN("[wwe13-model] model {:08x} mesh {}/{} slot {} (mesh slots {}): slot tables {:08x}/{:08x} not made - "
                    "texture {:08x} not placed (caller {:08x})",
                    model, mesh, PPC_LOAD_U32(model + 356), slot, n, a, b, ctx.r6.u32, uint32_t(ctx.lr));
      }
      ctx.r5.s64 = -1;
    }
  }
  __imp__sub_82AC00B0(ctx, base);
}

// Character shaders WWE '13 lacks: a model names its meshes' shader (effect) by name, looked up in the loaded effects
// (sub_82A9EE40: out, registry, 16-byte lower-case name). WWE '13 has ych_aniso_trans, ych_anisotropic, ych_cloth,
// ych_cloth_flex, ych_gear, ych_gear_flex, ych_ls, ych_reflect, ych_skin, ych_skin_flex, ych_trans, ych_transtiling.
// WWE 2K14 has more (Randy Savage's fringed jackets use ych_cloth_trans): a mesh whose shader is not found gets no
// texture slots, and the game crashed loading him. For the model loader's lookup (sub_82AC5198, returns to 82AC60E8)
// a name that is not found is now looked up again as the closest WWE '13 shader (transparent ones as ych_trans), and
// the mod's superstar loads. The name buffer is the caller's: its bytes are put back after the second lookup.
// WWE13_FX_LOOKUP_LOG=1 logs every effect name once with its handle (diagnostics).
#include <cstdlib>
#include <mutex>
#include <set>
namespace {
const char* CharShaderFallback(const char* n) {
  if (std::strncmp(n, "ych_", 4) != 0) return nullptr;
  if (std::strstr(n, "trans")) return "ych_trans";
  if (std::strstr(n, "aniso")) return "ych_anisotropic";
  if (std::strstr(n, "cloth")) return std::strstr(n, "flex") ? "ych_cloth_flex" : "ych_cloth";
  if (std::strstr(n, "skin")) return std::strstr(n, "flex") ? "ych_skin_flex" : "ych_skin";
  if (std::strstr(n, "reflect")) return "ych_reflect";
  return std::strstr(n, "flex") ? "ych_gear_flex" : "ych_gear";
}
}  // namespace
extern "C" PPC_FUNC(__imp__sub_82A9EE40);
extern "C" PPC_FUNC(sub_82A9EE40) {
  static const bool log = [] { const char* v = std::getenv("WWE13_FX_LOOKUP_LOG"); return v && v[0] == '1'; }();
  const uint32_t out = ctx.r3.u32, reg = ctx.r4.u32, name = ctx.r5.u32, caller = uint32_t(ctx.lr);
  char n[17] = {};
  for (int i = 0; i < 16 && name; ++i) n[i] = char(PPC_LOAD_U8(name + i));
  __imp__sub_82A9EE40(ctx, base);
  const char* fb = nullptr;
  if (caller == 0x82AC60E8u && name && out && !PPC_LOAD_U32(out + 4) && (fb = CharShaderFallback(n)) &&
      std::strcmp(fb, n) != 0) {
    for (int i = 0; i < 16; ++i) PPC_STORE_U8(name + i, uint8_t(i < int(std::strlen(fb)) ? fb[i] : 0));
    ctx.r3.u64 = out;
    ctx.r4.u64 = reg;
    ctx.r5.u64 = name;
    __imp__sub_82A9EE40(ctx, base);
    for (int i = 0; i < 16; ++i) PPC_STORE_U8(name + i, uint8_t(n[i]));
    static std::mutex mu;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> l(mu);
    if (said.size() < 64 && said.insert(n).second)
      REXLOG_WARN("[wwe13-fx] character shader '{}' is not in WWE '13: drawn with '{}' ({})", n, fb,
                  PPC_LOAD_U32(out + 4) ? "found" : "not found either");
  }
  if (log) {
    for (char& c : n) if (c && (c < 32 || c > 126)) c = '.';
    static std::mutex mu;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> l(mu);
    if (seen.size() < 600 && seen.insert(n).second)
      REXLOG_INFO("[wwe13-fx] '{}' -> {:08x} {:08x} (caller {:08x})", n, PPC_LOAD_U32(out), PPC_LOAD_U32(out + 4),
                  caller);
  }
}
