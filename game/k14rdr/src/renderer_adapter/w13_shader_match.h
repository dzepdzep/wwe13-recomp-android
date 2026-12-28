// WWE '13 port (not in 2K14): the wrestler pixel programs neither 2K14's table nor w13_shader_alias.tsv knows, matched while the game runs.
//
// A draw whose program has no variant is left out, so a wrestler with an unknown skin / attire program is invisible (GitHub issue 24: the
// Superstar Threads editor draws the body with its own recolour programs, edit.pac EDIT/STS, which no match ever shows). This is
// tools/k14port/shader_match.py's rule in C++: decode which float constants and texture slots the microcode reads, compare them with every
// 2K14 variant's (fx_registry.h), take the closest. Only for the yCh_* (wrestler) pixel programs, and only when nothing else knows the hash;
// everything else stays as it was (the vertex programs are byte-identical to 2K14's; 9926BF42E48EFDBB is left out on purpose).
//
// Header only, no SDK or game includes: tools/k14port/shader_match_check.cpp runs this code on dumped programs.
#pragma once
#include <algorithm>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>
#include <vector>

#include "../renderer/shaders/spv/fx_registry.h"

namespace rdr_adapter::w13_shader_match {

struct Signature {
  std::bitset<256> consts;   // float constants an ALU operation reads
  uint32_t slots = 0;        // texture slots a fetch samples
};

// Pixel microcode (big-endian dwords, as in guest memory) -> what it reads. The control flow is walked, not run: every exec clause counts.
inline Signature Decode(const uint8_t* code, uint32_t bytes) {
  Signature sig;
  const uint32_t dwords = bytes / 4;
  const auto be = [&](uint32_t i) {
    const uint8_t* p = code + size_t(i) * 4;
    return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
  };
  const auto vector_args = [](uint32_t op) -> uint32_t {
    if ((op >= 8 && op <= 10) || op == 19 || op == 29) return 1;
    if ((op >= 11 && op <= 14) || op == 17) return 3;
    return 2;
  };
  uint32_t bound = dwords / 3;   // the control flow ends where the first clause begins
  for (uint32_t pair = 0; pair < bound; ++pair) {
    const uint32_t w0 = be(3 * pair), w1 = be(3 * pair + 1), w2 = be(3 * pair + 2);
    const uint64_t cf[2] = {uint64_t(w0) | uint64_t(w1 & 0xFFFF) << 32, uint64_t(w1 >> 16) | uint64_t(w2) << 16};
    for (const uint64_t c : cf) {
      const uint32_t opcode = uint32_t(c >> 44) & 0xF;
      if (!((opcode >= 1 && opcode <= 6) || opcode == 13 || opcode == 14)) continue;   // exec / exec_end and their conditional forms
      const uint32_t address = uint32_t(c) & 0xFFF, count = uint32_t(c >> 12) & 7, sequence = uint32_t(c >> 16) & 0xFFF;
      if (!count) continue;
      bound = std::min(bound, address);
      for (uint32_t k = 0; k < count; ++k) {
        const uint32_t at = (address + k) * 3;
        if (at + 3 > dwords) continue;
        const uint32_t f0 = be(at), f1 = be(at + 1), f2 = be(at + 2);
        (void)f1;
        if (sequence >> (2 * k) & 1) {
          if ((f0 & 0x1F) == 1) sig.slots |= 1u << (f0 >> 20 & 0x1F);
          continue;
        }
        const uint32_t vec_op = f2 >> 24 & 0x1F, sca_op = f0 >> 26 & 0x3F, vec_mask = f0 >> 16 & 0xF, sca_mask = f0 >> 20 & 0xF;
        const bool vec_no_dest = (vec_op >= 20 && vec_op <= 27) || vec_op == 29, sca_no_dest = sca_op == 23 || sca_op == 24 || (sca_op >= 27 && sca_op <= 39);
        const uint32_t args = vec_mask || vec_no_dest ? vector_args(vec_op) : 0;
        const bool scalar = sca_op != 50 && (sca_mask || sca_no_dest);
        const uint32_t reg[3] = {f2 >> 16 & 0xFF, f2 >> 8 & 0xFF, f2 & 0xFF};
        const bool temp[3] = {(f2 >> 31 & 1) != 0, (f2 >> 30 & 1) != 0, (f2 >> 29 & 1) != 0};
        for (uint32_t s = 0; s < 3; ++s) {
          if (!(s < args || (s == 2 && scalar))) continue;
          if (!temp[s] || (s == 2 && sca_op >= 42 && sca_op <= 47)) sig.consts.set(reg[s]);
        }
      }
    }
  }
  return sig;
}

inline bool IsPixel(std::string_view name) {
  constexpr std::string_view kEnd = "_fragment";
  return name.size() > kEnd.size() && name.substr(name.size() - kEnd.size()) == kEnd;
}
inline bool IsWrestler(std::string_view name) { return name.substr(0, 4) == "yCh_"; }
inline bool IsChangeColour(std::string_view name) { return IsWrestler(name) && name.find("_change_color") != std::string_view::npos; }

// The slots a variant samples but WWE '13 has nothing for: its Threads editor has three masks (sub_830F0038: slots 7, 4, 14), 2K14's four
// (slot 2 = Mask4). WWE '13's muscle-flex skins hold another texture in slot 2, which must not be read as a mask: the slot is left empty
// (transparent black: that mask picks nothing).
inline uint32_t AbsentSlots(std::string_view name) { return IsChangeColour(name) ? 1u << 2 : 0u; }

struct Match {
  int variant = -1;    // index in kVariants, -1 = none good enough
  float score = 0.f;   // 1 = reads exactly the same
  int nearest = -1;    // the closest variant even when it is not good enough (for the log)
};

// Known wrestler programs score 0.96 and more, and no other program has a wrestler variant as its nearest. Lower than that on purpose: a
// wrestler shaded a little wrong is better than one that is not there.
inline constexpr float kLeastScore = 0.75f;

class Matcher {
 public:
  Matcher() {
    std::vector<bool> hashed(std::size(rdr::fx::kVariants));   // 2K14 draws with it: leaves out our own _pl / _debug twins, which need other inputs
    for (const rdr::fx::HashEntry& h : rdr::fx::kHashes) hashed[h.variant] = true;
    for (size_t i = 0; i < std::size(rdr::fx::kVariants); ++i) {
      const rdr::fx::Variant& v = rdr::fx::kVariants[i];
      if (!v.name || !IsPixel(v.name) || !hashed[i]) continue;
      Row row;
      row.index = int(i), row.name = v.name;
      for (uint32_t c = 0; c < v.constant_count; ++c) {
        const rdr::fx::ConstantRange& r = v.constants[c];
        if (r.reg > 255) continue;
        // a long range is an indexed array: the microcode may name its base or any element, both count as the base
        const uint32_t end = std::min<uint32_t>(256, uint32_t(r.reg) + r.count);
        if (r.count > 4) {
          row.consts.set(r.reg);
          for (uint32_t k = r.reg; k < end; ++k) row.arrays.set(k);
          row.ranges.push_back({r.reg, uint16_t(end)});
        } else {
          for (uint32_t k = r.reg; k < end; ++k) row.consts.set(k);
        }
      }
      for (uint32_t s = 0; s < v.sampler_count; ++s)
        if (v.samplers[s].slot < 32) row.slots |= 1u << v.samplers[s].slot;
      row.slots &= ~AbsentSlots(row.name);
      inputs_ |= row.consts | row.arrays;
      rows_.push_back(std::move(row));
    }
  }

  Match Find(const uint8_t* code, uint32_t bytes) const {
    return code && bytes >= 12 ? Find(Decode(code, bytes)) : Match{};
  }

  Match Find(Signature sig) const {
    Match out;
    for (uint32_t r = 240; r < 256; ++r)
      if (!inputs_[r]) sig.consts.reset(r);   // the compiler's literals sit at the top; no variant lists them as inputs
    const Row* best = nullptr;
    float score = 0.f;
    for (const Row& row : rows_) {
      const float s = Score(sig, row);
      // Equal scores (cloth, cloth_flex and cloth_trans read the same): the shortest name, the plain opaque effect.
      if (!best || s > score || (s == score && (row.name.size() < best->name.size() || (row.name.size() == best->name.size() && row.name < best->name)))) best = &row, score = s;
    }
    if (!best) return out;
    out.nearest = best->index, out.score = score;
    if (IsWrestler(best->name) && score >= kLeastScore) out.variant = best->index;
    return out;
  }

 private:
  struct Range {
    uint16_t first, end;
  };
  struct Row {
    int index = -1;
    std::string_view name;
    std::bitset<256> consts, arrays;
    std::vector<Range> ranges;
    uint32_t slots = 0;
  };
  static float Score(const Signature& sig, const Row& row) {
    std::bitset<256> consts = sig.consts & ~row.arrays;
    for (const Range& r : row.ranges)
      for (uint32_t k = r.first; k < r.end; ++k)
        if (sig.consts[k]) { consts.set(r.first); break; }
    consts |= sig.consts & row.consts;
    const auto ratio = [](size_t both, size_t any) { return any ? float(both) / float(any) : 1.f; };
    const std::bitset<32> have(sig.slots), want(row.slots);
    return 0.7f * ratio((consts & row.consts).count(), (consts | row.consts).count()) + 0.3f * ratio((have & want).count(), (have | want).count());
  }
  std::vector<Row> rows_;
  std::bitset<256> inputs_;
};

// The programs matched in this run. One writer at a time (the reader, when it first meets a program, before any draw of it is handed on);
// readers take no lock.
class Found {
 public:
  static constexpr size_t kMax = 128;
  // -2 = not looked at yet, -1 = looked at, no match, else the variant.
  int Lookup(uint64_t hash) const {
    const size_t n = count_.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i)
      if (entries_[i].hash == hash) return entries_[i].variant;
    return -2;
  }
  bool Add(uint64_t hash, int variant) {
    const size_t n = count_.load(std::memory_order_relaxed);
    if (n >= kMax) return false;
    entries_[n] = {hash, variant};
    count_.store(n + 1, std::memory_order_release);
    return true;
  }

 private:
  struct Entry {
    uint64_t hash = 0;
    int variant = -1;
  };
  Entry entries_[kMax];
  std::atomic<size_t> count_{0};
};

}  // namespace rdr_adapter::w13_shader_match
