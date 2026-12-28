// WWE '13 port: runs the reader's own matcher (game/k14rdr/src/renderer_adapter/w13_shader_match.h) on dumped pixel programs, and compares
// its answer with what 2K14's table or w13_shader_alias.tsv says. The dumps are game data: local only, never commit them.
//
//   clang++ -std=c++20 -O1 tools/k14port/shader_match_check.cpp game/k14rdr/src/renderer/shaders/spv/fx_spv_data.cpp -o /tmp/smc
//   /tmp/smc <dump dir> tools/k14port/w13_shader_alias.tsv
//
// Exit code 1 = a wrestler program got a different variant, or a program of another kind was taken for a wrestler one.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>

#include "../../game/k14rdr/src/renderer_adapter/w13_shader_match.h"

// The Threads editor's programs are in no dump yet: 2K14's change-colour programs with WWE '13's differences (12 colours instead of 16, no
// Mask4; with and without the slot 6 / muscle-flex differences its other wrestler programs show). Each must come back as a change-colour
// variant with the same cube / shadow / wrinkle parts and the same body kind (skin or attire). Returns the number that did not.
static int CheckChangeColour(const rdr_adapter::w13_shader_match::Matcher& matcher) {
  using namespace rdr_adapter::w13_shader_match;
  const auto parts = [](std::string n) {   // cloth, gear and their _flex forms are the same SPIR-V, _trans has one alpha multiply more; all read the same inputs: compared as one
    if (n.rfind("yCh_gear", 0) == 0) n.replace(0, 8, "yCh_cloth");
    for (const char* k : {"_flex", "_trans"})
      if (const size_t at = n.find(k); at != std::string::npos) n.erase(at, std::string(k).size());
    return n;
  };
  std::map<uint32_t, int> seen;
  for (const auto& h : rdr::fx::kHashes) seen[h.variant] = 1;
  int tried = 0, bad = 0;
  float least = 1.f;
  for (const auto& [index, one] : seen) {
    const rdr::fx::Variant& v = rdr::fx::kVariants[index];
    if (!IsPixel(v.name) || !IsChangeColour(v.name)) continue;
    for (int kind = 0; kind < 4; ++kind) {
      Signature sig;
      for (uint32_t c = 0; c < v.constant_count; ++c)
        for (uint32_t r = v.constants[c].reg; r < uint32_t(v.constants[c].reg) + v.constants[c].count && r < 256; ++r)
          if (!(v.constants[c].reg == 16 && r >= 28)) sig.consts.set(r);
      sig.consts.set(254), sig.consts.set(255);
      for (uint32_t s = 0; s < v.sampler_count; ++s) sig.slots |= 1u << v.samplers[s].slot;
      sig.slots &= ~(1u << 2);
      if (kind & 1) sig.slots &= ~(1u << 6);
      if (kind & 2) sig.slots |= 1u << 2, sig.consts.set(249), sig.consts.set(250);
      const Match m = matcher.Find(sig);
      ++tried;
      least = m.score < least ? m.score : least;
      const std::string got = m.variant >= 0 ? rdr::fx::kVariants[m.variant].name : "(none)";
      if (parts(got) != parts(v.name)) ++bad, std::printf("CHANGE-COLOUR %s (kind %d) -> %s %.3f\n", v.name, kind, got.c_str(), m.score);
    }
  }
  std::printf("change-colour programs made from 2K14's: %d tried, %d matched to something else, lowest score %.3f\n", tried, bad, least);
  return bad;
}

int main(int argc, char** argv) {
  if (argc < 3) return std::puts("usage: shader_match_check <dump dir> <alias tsv>"), 2;
  std::map<uint64_t, std::string> names;
  std::ifstream tsv(argv[2]);
  for (std::string line; std::getline(tsv, line);) {
    const size_t a = line.find('\t');
    if (line.empty() || line[0] == '#' || a == std::string::npos) continue;
    names[std::strtoull(line.substr(0, a).c_str(), nullptr, 16)] = line.substr(a + 1, line.find('\t', a + 1) - a - 1);
  }
  for (const auto& h : rdr::fx::kHashes) names[h.hash] = rdr::fx::kVariants[h.variant].name;
  const rdr_adapter::w13_shader_match::Matcher matcher;
  int right = 0, wrong = 0, other = 0, taken = 0, unknown = 0;
  std::map<std::string, std::filesystem::path> files;
  for (const auto& e : std::filesystem::directory_iterator(argv[1]))
    if (e.path().extension() == ".ps") files[e.path().stem().string()] = e.path();
  for (const auto& [stem, path] : files) {
    std::ifstream in(path, std::ios::binary);
    const std::string code((std::istreambuf_iterator<char>(in)), {});
    const auto m = matcher.Find(reinterpret_cast<const uint8_t*>(code.data()), uint32_t(code.size()));
    const char* got = m.variant >= 0 ? rdr::fx::kVariants[m.variant].name : "(none)";
    const auto known = names.find(std::strtoull(stem.c_str(), nullptr, 16));
    const char* verdict;
    if (known == names.end()) verdict = "NEW", ++unknown;
    else if (known->second.rfind("yCh_", 0) == 0) verdict = known->second == got ? "ok" : "DIFFERENT", ++(known->second == got ? right : wrong);
    else verdict = m.variant < 0 ? "left alone" : "TAKEN", ++(m.variant < 0 ? other : taken);
    std::printf("%-10s %s %.3f %s%s%s  nearest %s\n", verdict, stem.c_str(), m.score, got, known != names.end() ? "  table: " : "", known != names.end() ? known->second.c_str() : "",
                m.nearest >= 0 ? rdr::fx::kVariants[m.nearest].name : "-");
  }
  std::printf("wrestler programs: %d right, %d different; others: %d left alone, %d taken for a wrestler's; not in any table: %d\n", right, wrong, other, taken, unknown);
  const int bad = CheckChangeColour(matcher);
  return wrong || taken || bad ? 1 : 0;
}
