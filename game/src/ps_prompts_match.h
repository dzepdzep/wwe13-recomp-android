// WWE '13: finds the game's Xbox button pictures in any small texture and puts our PlayStation icons in their place.
// The pictures to look for come from the game's own icon sheet while it runs (nothing of the game is stored here).
// Used by ps_prompts.cpp; no game or SDK headers, so it can be tested on a PC.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace wwe13_ps_match {
struct Image {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // RGBA
  const uint8_t* at(int x, int y) const { return &px[(size_t(y) * w + x) * 4]; }
  uint8_t* at(int x, int y) { return &px[(size_t(y) * w + x) * 4]; }
};
struct Box { int x0 = 0, y0 = 0, x1 = 0, y1 = 0; int w() const { return x1 - x0; } int h() const { return y1 - y0; } };

constexpr int kGrid = 24, kSolid = 40;  // (alpha above kSolid belongs to an icon)

inline Box Bounds(const Image& im, int thr) {
  Box b{im.w, im.h, 0, 0};
  for (int y = 0; y < im.h; ++y)
    for (int x = 0; x < im.w; ++x)
      if (im.at(x, y)[3] > thr) b = {std::min(b.x0, x), std::min(b.y0, y), std::max(b.x1, x + 1), std::max(b.y1, y + 1)};
  return b.x1 > b.x0 ? b : Box{};
}

// The mean colour (premultiplied) of the part [x0, x1) x [y0, y1) of the picture, 0..255.
inline void Mean(const Image& im, double x0, double y0, double x1, double y1, double out[4]) {
  double sum[4] = {}, area = 0;
  for (int y = std::max(0, int(std::floor(y0))); y < std::min(im.h, int(std::ceil(y1))); ++y) {
    const double wy = std::min<double>(y + 1, y1) - std::max<double>(y, y0);
    for (int x = std::max(0, int(std::floor(x0))); x < std::min(im.w, int(std::ceil(x1))); ++x) {
      const double k = wy * (std::min<double>(x + 1, x1) - std::max<double>(x, x0));
      if (k <= 0) continue;
      const uint8_t* p = im.at(x, y);
      const double a = p[3] / 255.0;
      for (int c = 0; c < 3; ++c) sum[c] += p[c] * a * k;
      sum[3] += p[3] * k;
      area += k;
    }
  }
  for (int c = 0; c < 4; ++c) out[c] = area > 0 ? sum[c] / area : 0;
}

using Print = std::vector<float>;  // (kGrid x kGrid mean colours of a box)
inline Print MakePrint(const Image& im, const Box& b) {
  Print p(kGrid * kGrid * 4);
  for (int gy = 0; gy < kGrid; ++gy)
    for (int gx = 0; gx < kGrid; ++gx) {
      double m[4];
      Mean(im, b.x0 + double(b.w()) * gx / kGrid, b.y0 + double(b.h()) * gy / kGrid, b.x0 + double(b.w()) * (gx + 1) / kGrid,
           b.y0 + double(b.h()) * (gy + 1) / kGrid, m);
      for (int c = 0; c < 4; ++c) p[(gy * kGrid + gx) * 4 + c] = float(m[c]);
    }
  return p;
}

struct Template { int icon; float aspect; Print print; };
struct Hit { int icon; Box box; float diff, letter; };

inline float Diff(const Print& a, const Print& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += std::fabs(a[i] - b[i]);
  return float(s / a.size());
}

// How alike the letters are: the correlation of the brightness in the middle of the two boxes (1 = the same, 0 = nothing).
inline float Letter(const Print& a, const Print& b) {
  constexpr int lo = kGrid / 6, hi = kGrid - kGrid / 6, n = (hi - lo) * (hi - lo);
  double ma = 0, mb = 0, saa = 0, sbb = 0, sab = 0;
  // (the darkest of the three colours: a white letter stands out on every button's colour)
  const auto v = [](const Print& p, int x, int y) { const float* c = &p[(y * kGrid + x) * 4]; return double(std::min({c[0], c[1], c[2]})); };
  for (int y = lo; y < hi; ++y) for (int x = lo; x < hi; ++x) ma += v(a, x, y) / n, mb += v(b, x, y) / n;
  for (int y = lo; y < hi; ++y)
    for (int x = lo; x < hi; ++x) {
      const double da = v(a, x, y) - ma, db = v(b, x, y) - mb;
      saa += da * da, sbb += db * db, sab += da * db;
    }
  return saa / n < 100 || sbb / n < 100 ? 0.0f : float(sab / std::sqrt(saa * sbb));
}

// The closest template for a box (icon -1: none has its shape).
inline Hit Closest(const Image& im, const Box& b, const std::vector<Template>& templates) {
  Hit best{-1, b, 1e9f, 0.0f};
  const float aspect = float(b.w()) / float(b.h());
  Print p;
  for (const Template& t : templates) {
    if (aspect > t.aspect * 1.22f || aspect < t.aspect / 1.22f) continue;
    if (p.empty()) p = MakePrint(im, b);
    const float d = Diff(p, t.print), l = Letter(p, t.print);
    if (d - 20 * l < best.diff - 20 * best.letter) best = {t.icon, b, d, l};
  }
  return best;
}

// The separate opaque shapes of a texture.
inline std::vector<Box> Shapes(const Image& im, int solid = kSolid) {
  std::vector<Box> out;
  std::vector<uint8_t> seen(size_t(im.w) * im.h);
  std::vector<int> todo;
  for (int s = 0; s < im.w * im.h; ++s) {
    if (seen[s] || im.px[size_t(s) * 4 + 3] <= solid) continue;
    Box b{im.w, im.h, 0, 0};
    seen[s] = 1, todo.push_back(s);
    while (!todo.empty()) {
      const int i = todo.back(), x = i % im.w, y = i / im.w;
      todo.pop_back();
      b = {std::min(b.x0, x), std::min(b.y0, y), std::max(b.x1, x + 1), std::max(b.y1, y + 1)};
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= im.w || ny >= im.h) continue;
          const int n = ny * im.w + nx;
          if (!seen[n] && im.px[size_t(n) * 4 + 3] > solid) seen[n] = 1, todo.push_back(n);
        }
    }
    out.push_back(b);
  }
  return out;
}

constexpr float kSame = 26.0f, kLetter = 0.8f;  // (up to which mean difference of 255, and from which letter, it is that button)
inline bool Same(const Hit& h) { return h.icon >= 0 && h.diff <= kSame && h.letter >= kLetter; }

// The buttons in a texture; `near` gets the shapes that come close but are not taken (for the log).
inline std::vector<Hit> Find(const Image& im, const std::vector<Template>& templates, std::vector<Hit>* near = nullptr) {
  std::vector<Hit> hits;
  for (const Box& outer : Shapes(im)) {
    if (outer.w() < 12 || outer.h() < 12) continue;
    Hit best = Closest(im, outer, templates);
    if (!Same(best)) {  // (a button inside a glow: the more solid shapes in it)
      for (const int solid : {110, 170, 220})
        for (const Box& b : Shapes(im, solid)) {
          if (b.w() < 12 || b.h() < 12 || b.x0 < outer.x0 || b.y0 < outer.y0 || b.x1 > outer.x1 || b.y1 > outer.y1) continue;
          if (const Hit h = Closest(im, b, templates); h.icon >= 0 && h.diff - 20 * h.letter < best.diff - 20 * best.letter) best = h;
        }
    }
    if (Same(best)) hits.push_back(best);
    else if (near && best.icon >= 0 && best.diff < 45 && best.letter > 0.3f) near->push_back(best);
  }
  return hits;
}

// The art, as large as fits, in the middle of the box; what was in the box (and its soft edge) goes.
inline void Place(Image& im, const Box& box, const Image& art, bool round) {
  const Box a = Bounds(art, 8);
  if (!a.w()) return;
  for (int y = std::max(0, box.y0 - 1); y < std::min(im.h, box.y1 + 1); ++y)
    for (int x = std::max(0, box.x0 - 1); x < std::min(im.w, box.x1 + 1); ++x) {
      const double dx = (x + 0.5 - (box.x0 + box.x1) / 2.0) / (box.w() / 2.0 + 1), dy = (y + 0.5 - (box.y0 + box.y1) / 2.0) / (box.h() / 2.0 + 1);
      if (!round || dx * dx + dy * dy <= 1) std::fill_n(im.at(x, y), 4, uint8_t(0));  // (round: a glow around it stays)
    }
  const double s = std::min(double(box.w()) / a.w(), double(box.h()) / a.h());
  const double ox = box.x0 + (box.w() - a.w() * s) / 2, oy = box.y0 + (box.h() - a.h() * s) / 2;
  for (int y = std::max(0, box.y0 - 1); y < std::min(im.h, box.y1 + 1); ++y)
    for (int x = std::max(0, box.x0 - 1); x < std::min(im.w, box.x1 + 1); ++x) {
      double m[4], x0 = (x - ox) / s + a.x0, y0 = (y - oy) / s + a.y0, x1 = x0 + 1 / s, y1 = y0 + 1 / s;
      if (1 / s < 1) x0 -= 0.5 * (1 - 1 / s), x1 += 0.5 * (1 - 1 / s), y0 -= 0.5 * (1 - 1 / s), y1 += 0.5 * (1 - 1 / s);
      if (x1 <= a.x0 || y1 <= a.y0 || x0 >= a.x1 || y0 >= a.y1) continue;
      Mean(art, x0, y0, x1, y1, m);
      if (m[3] < (round ? 128 : 1) && im.at(x, y)[3] > m[3]) continue;  // (the glow behind the soft edge)
      if (m[3] < 1) continue;
      uint8_t* p = im.at(x, y);
      for (int c = 0; c < 3; ++c) p[c] = uint8_t(std::min(255.0, m[c] * 255.0 / m[3] + 0.5));
      p[3] = uint8_t(m[3] + 0.5);
    }
}

// The next smaller mip level.
inline Image Half(const Image& im) {
  Image o;
  o.w = std::max(1, im.w / 2), o.h = std::max(1, im.h / 2);
  o.px.resize(size_t(o.w) * o.h * 4);
  for (int y = 0; y < o.h; ++y)
    for (int x = 0; x < o.w; ++x) {
      double m[4];
      Mean(im, double(x) * im.w / o.w, double(y) * im.h / o.h, double(x + 1) * im.w / o.w, double(y + 1) * im.h / o.h, m);
      uint8_t* p = o.at(x, y);
      for (int c = 0; c < 3; ++c) p[c] = m[3] >= 1 ? uint8_t(std::min(255.0, m[c] * 255.0 / m[3] + 0.5)) : 0;
      p[3] = uint8_t(m[3] + 0.5);
    }
  return o;
}
}  // namespace wwe13_ps_match
