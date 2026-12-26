// WWE '13 (not part of Jarrod's renderer): the triangle order of hair converted from an older game (game/tools/charport).
//
// Hair is drawn alpha-tested, blended AND with depth write (piece_draw_rule.h), so a model must list its inner layers before its
// outer strands: WWE '13 / 2K14 hair does. SvR 2009's does not: an outer strand drawn first is blended with the skin or the
// background behind it, and its depth then keeps the dark hair under it out. Matt Hardy '09 had skin-coloured strands on the back
// of his head (Flip 2, 2026-12-26). Here the triangles are put in order from the head outwards, when the model is loaded.
//
// Only for wrestlers of a mod whose roster.txt says charport made it. WWE13_K14_HAIR_SORT=0 (env_user.txt) turns it off.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "../assets/asset_model.h"

namespace rdr_scene::hair_order {

inline bool IsHairKey(int src_kind, int src_key) { return src_kind == 2 && src_key >= 10000 && src_key < 11000; }

// "ch111.pac" -> 111; -1 = another name
inline int WrestlerOfPac(const std::string& pac) {
  int id = -1, end = 0;
  if ((std::sscanf(pac.c_str(), "ch%d.pac%n", &id, &end) == 1 || std::sscanf(pac.c_str(), "CH%d.PAC%n", &id, &end) == 1) && size_t(end) == pac.size()) return id;
  return -1;
}

// The ids of one roster.txt ("<id>|..." per line), if its comment says charport made it.
inline void ParseRoster(const std::string& text, std::vector<int>& ids) {
  if (text.find("charport") == std::string::npos) return;
  for (size_t i = 0; i < text.size();) {
    size_t e = text.find('\n', i);
    if (e == std::string::npos) e = text.size();
    int id = 0;
    char bar = 0;
    if (std::sscanf(text.substr(i, std::min<size_t>(e - i, 16)).c_str(), "%d%c", &id, &bar) == 2 && bar == '|') ids.push_back(id);
    i = e + 1;
  }
}

inline const std::vector<int>& ConvertedIds() {
  static const std::vector<int> ids = [] {
    std::vector<int> out;
    const char* off = std::getenv("WWE13_K14_HAIR_SORT");
    const char* list = std::getenv("REX_MOD_OVERLAYS");
    if ((off && *off == '0') || !list) return out;
    const std::string all(list);
    for (size_t i = 0; i <= all.size();) {
      size_t e = all.find(';', i);
      if (e == std::string::npos) e = all.size();
      if (e > i)
        if (FILE* f = std::fopen((all.substr(i, e - i) + "/roster.txt").c_str(), "rb")) {
          std::string text;
          char buf[4096];
          for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
          std::fclose(f);
          ParseRoster(text, out);
        }
      i = e + 1;
    }
    return out;
  }();
  return ids;
}
inline bool IsConverted(const std::string& pac) {
  const std::vector<int>& ids = ConvertedIds();
  return !ids.empty() && std::find(ids.begin(), ids.end(), WrestlerOfPac(pac)) != ids.end();
}

// The head the hair sits on: a ball under the crown, and the line straight down from its middle (long hair hangs around that).
struct Head {
  float c[3] = {0, 0, 0};
  float up = 1.f;   // +1: y grows upwards
  bool ok = false;
  float Out(const float* p) const {
    const float dx = p[0] - c[0], dz = p[2] - c[2], dy = std::max(0.f, (p[1] - c[1]) * up);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
};

// `body_mid_y`: the middle of the whole model (the hair is at its upper end: which way is up).
inline Head HeadOf(const std::vector<const assets::Mesh*>& hair, float body_mid_y) {
  Head h;
  float lo = 1e30f, hi = -1e30f;
  size_t n = 0;
  for (const assets::Mesh* m : hair)
    for (const assets::Vertex& v : m->vertices)
      if (std::isfinite(v.pos[0] + v.pos[1] + v.pos[2])) lo = std::min(lo, v.pos[1]), hi = std::max(hi, v.pos[1]), ++n;
  if (n < 3 || !(hi > lo)) return h;
  h.up = (lo + hi) * 0.5f >= body_mid_y ? 1.f : -1.f;
  const float crown = h.up > 0 ? hi : lo;
  // the cap: what is within 11 units of the crown (a WWE '13 head is about 22 high: 1 unit = 1 cm), or the upper half of very short hair
  const float cap = std::min(11.f, (hi - lo) * 0.5f);
  float mn[2] = {1e30f, 1e30f}, mx[2] = {-1e30f, -1e30f};
  for (const assets::Mesh* m : hair)
    for (const assets::Vertex& v : m->vertices) {
      if (!std::isfinite(v.pos[0] + v.pos[1] + v.pos[2]) || std::fabs(v.pos[1] - crown) > cap) continue;
      mn[0] = std::min(mn[0], v.pos[0]), mx[0] = std::max(mx[0], v.pos[0]);
      mn[1] = std::min(mn[1], v.pos[2]), mx[1] = std::max(mx[1], v.pos[2]);
    }
  h.c[0] = (mn[0] + mx[0]) * 0.5f, h.c[2] = (mn[1] + mx[1]) * 0.5f;
  h.c[1] = crown - h.up * std::max(cap, (mx[0] - mn[0]) * 0.5f);
  h.ok = true;
  return h;
}

// Triangles from the head outwards; the same triangles, another order. Returns how many moved.
inline size_t Sort(const assets::Mesh& m, const Head& h, std::vector<uint32_t>& indices) {
  const size_t tris = m.indices.size() / 3;
  std::vector<float> key(tris);
  for (size_t t = 0; t < tris; ++t) {
    float p[3] = {0, 0, 0};
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) p[k] += m.vertices[m.indices[t * 3 + size_t(c)]].pos[k] / 3.f;
    key[t] = h.Out(p);
    if (!std::isfinite(key[t])) key[t] = 0.f;
  }
  std::vector<uint32_t> order(tris);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return key[a] < key[b]; });
  indices.resize(tris * 3);
  size_t moved = 0;
  for (size_t t = 0; t < tris; ++t) {
    moved += order[t] != t;
    for (size_t c = 0; c < 3; ++c) indices[t * 3 + c] = m.indices[size_t(order[t]) * 3 + c];
  }
  return moved;
}

inline float MeanOut(const assets::Mesh& m, const Head& h) {
  double s = 0;
  for (const assets::Vertex& v : m.vertices) s += double(h.Out(v.pos));
  return m.vertices.empty() ? 0.f : float(s / double(m.vertices.size()));
}

}  // namespace rdr_scene::hair_order
