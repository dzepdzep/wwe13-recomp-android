// modmerge: the enabled mods' shared game files merged into one overlay folder (k14port --merge), plus the fix-ups
// several mods need together.
//
//   k14port --merge --w13 <WWE '13 folder> --out <merged folder> <mod folder> [<mod folder> ...]   (load order)
//
// Mods ship whole copies of the game's shared files (pac/m3.pac, pac/misc.pac, pac/menu/menuHD.pac, pac/mot0*.pac,
// sound/Music.pck, plist360*). Fine for one mod; with two, the later mod's copy hides the earlier one's changes, and its
// plist360 (the game's cache of every pac's directory) no longer matches the other mod's pacs, so the game reads wrong
// offsets / sizes (2026-12-01: the Hardys + the 2K14 superstars crashed 80 s in, a 9 MB allocation from a stale size).
// The merge, against the game's own files ("base"), one mod after the other:
//  - pacs: entry by entry; PACH entries part by part, nested PACHs (motion banks > phases > move ids, select-screen
//    faces by superstar id) down to the leaves; MOVS/WAZE (move records, byte by byte within a record two mods both
//    changed), MDAT/PRM part 0 (move tables, the layout of mvwork/newmoves.py) and part 5 (SMB: frame windows, rows by
//    move id; charport/moves09.py) record by record. Two mods changing the same leaf differently: the later mod wins.
//  - new move ids: a later mod's new move under an id an earlier mod already uses for another new move (the Hardys'
//    moves09 ids and 2K14's own ids met on 12 ids) gets a free id of the same hundred (the hundred is the move's kind and
//    its PRM event segment): in its WAZE record, PRM rows, SMB rows, motions, its superstars' movesets (roster.txt) and
//    its moves.txt.
//  - moves.txt: a line for every new move id no mod declares (mod_moves.cpp: the game keeps a motion record only for ids
//    its category lists know; without a line, a new grapple's attacker part stands still). The base: a WWE '13 move in
//    the same motion groups and banks (where mvwork/newmoves.py put 2K14's moves), the nearest id.
//  - Wwise packages (sound/*.pck): banks object by object, media by id, the mods' streams added. Two mods rewiring the
//    same music carrier (the sound of a Play_MUS_<n> event, given their song): the later mod's song moves to a free
//    carrier (519-578, k14port's range).
//  - roster.txt: the lines of superstars whose music carrier or move ids changed (roster_mods.cpp: a later line wins).
//  - plist360*.def/.arc: the game's, with a record for every pac the mods provide (merged or not).
//  - downloadable content: a DLC brings whole copies of the move tables (pac/m3_dlc03.pac, misc_dlc03.pac) and the game
//    reads those instead of its own, so the mods' new moves had no rows at all with a DLC installed (a grapple under a
//    new id never ended, 2026-12-28). The mods are merged into each DLC's copies too, as dlcdata/<pac>.bin: mod_dlc.cpp
//    puts them in place when the game loads that copy (the DLC's own files and catalogs stay as they are). A mod's new
//    move under an id the DLC uses for a move of its own gets a free id, like one of an earlier mod.
// Other files two mods both have: the later mod's (the overlay order), as before.
// for.txt lists the mods merged (the game uses this folder for exactly that list); sig.txt skips an unchanged merge.
#include "k14port_io.h"

#include <sys/stat.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

namespace {

constexpr const char* kVersion = "modmerge 7";
int g_conflicts = 0;
using IdMap = std::map<uint32_t, uint32_t>;

std::string lower(std::string s) {
  for (auto& c : s) c = char(std::tolower(uint8_t(c)));
  return s;
}
bool is_dir(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
Bytes read_file_or_empty(const std::string& p) { return file_exists(p) ? read_file(p) : Bytes(); }
void remove_tree(const std::string& p) {
  if (is_dir(p))
    for (const auto& n : list_dir(p)) remove_tree(p + "/" + n);
  std::remove(p.c_str());
}
std::string stamp(const std::string& p) {
  struct stat st;
  if (::stat(p.c_str(), &st) != 0) return "-";
  return std::to_string(uint64_t(st.st_size)) + ":" + std::to_string(int64_t(st.st_mtime));
}
// every file under dir: lower-case relative path -> relative path as it is
void walk(const std::string& dir, const std::string& rel, std::map<std::string, std::string>* out) {
  for (const auto& n : list_dir(rel.empty() ? dir : dir + "/" + rel)) {
    const std::string r = rel.empty() ? n : rel + "/" + n;
    if (is_dir(dir + "/" + r))
      walk(dir, r, out);
    else
      (*out)[lower(r)] = r;
  }
}
// a file of the game folder, whatever the case of its names (Android storage is case sensitive)
std::string game_path(const std::string& root, const std::string& rel) {
  std::string path = root;
  size_t a = 0;
  while (a < rel.size()) {
    size_t b = rel.find('/', a);
    if (b == std::string::npos) b = rel.size();
    const std::string part = rel.substr(a, b - a);
    std::string hit = part;
    for (const auto& n : list_dir(path))
      if (lower(n) == lower(part)) {
        hit = n;
        break;
      }
    path += "/" + hit;
    a = b + 1;
  }
  return path;
}
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> f;
  size_t a = 0;
  for (;;) {
    size_t p = s.find(c, a);
    f.push_back(s.substr(a, p == std::string::npos ? std::string::npos : p - a));
    if (p == std::string::npos) return f;
    a = p + 1;
  }
}
std::vector<std::string> lines_of(const Bytes& b) {
  std::vector<std::string> out;
  for (auto& l : split(std::string(b.begin(), b.end()), '\n')) {
    std::string x = l;
    if (!x.empty() && x.back() == '\r') x.pop_back();
    out.push_back(x);
  }
  return out;
}

// equal but for trailing zero padding (entries are stored in 256-byte units)
bool same(const Bytes& a, const Bytes& b) {
  size_t na = a.size(), nb = b.size();
  while (na && !a[na - 1]) --na;
  while (nb && !b[nb - 1]) --nb;
  return na == nb && std::equal(a.begin(), a.begin() + long(na), b.begin());
}
bool packed(const Bytes& b) { return magic(b, "BPE ") || magic(b, "ZLIB"); }
size_t pach_align(const Bytes& d) {
  if (d.size() < 8) return 4;
  const uint32_t n = le32(&d[4]);
  if (n < 2 || 8 + 12 * size_t(n) > d.size()) return 4;
  const size_t ds = 8 + 12 * size_t(n);
  for (uint32_t i = 0; i < n; ++i)
    if ((ds + le32(&d[8 + 12 * i + 4])) % 16) return 4;
  return 16;
}
// "ZLIB", the second word of the one it replaces, packed size, size, the stream (a match reads the full motion records so)
Bytes zlib_wrap(const Bytes& like, const Bytes& data) {
  uLongf n = compressBound(uLong(data.size()));
  Bytes out(16 + n);
  if (compress2(&out[16], &n, data.data(), uLong(data.size()), 9) != Z_OK) fail("zlib");
  std::copy(like.begin(), like.begin() + 8, out.begin());
  put_le32(&out[8], uint32_t(n));
  put_le32(&out[12], uint32_t(data.size()));
  out.resize(16 + n);
  return out;
}
Bytes wrap_like(const Bytes& like, const Bytes& data) {
  if (magic(like, "ZLIB") && like.size() >= 16 && !data.empty()) return zlib_wrap(like, data);
  return packed(like) ? (data.empty() ? bpe_store_wrap(data) : bpe_compress_wrap(data)) : data;
}

// ------------------------------------------------------------------------------------------------ move tables
// MOVS/WAZE (tools/pac/newmoves.py): a 336-byte header (u32 count at 4, u16 list lengths of the 163 categories from 8),
// then 160-byte records: 3 x u64 category masks, name at 24, owner superstar u16 at 128, move id u16 at 152; the named
// records first, by name (the game lists only the first N, N = the records with a name), and a tail. (Records were once
// cut at 40, 24 bytes off, here too: an added move carried its neighbour's masks and sat after the unnamed ones.)
constexpr size_t kWazeHead = 336, kWazeRec = 160, kWazeId = 152, kWazeCats = 163;
std::vector<Bytes> waze_recs(const Bytes& u) {
  std::vector<Bytes> r;
  if (u.size() < kWazeHead) return r;
  const uint32_t n = le32(&u[4]);
  for (uint32_t i = 0; i < n && kWazeHead + kWazeRec * size_t(i + 1) <= u.size(); ++i)
    r.push_back(sub(u, kWazeHead + kWazeRec * size_t(i), kWazeRec));
  return r;
}
uint16_t waze_id(const Bytes& r) { return le16(&r[kWazeId]); }
// sort key of a move's name: words as they are, numbers by value ("Clothesline 10" after "Clothesline 9")
std::string waze_key(const Bytes& r) {
  std::string k, num;
  auto flush = [&] {
    if (!num.empty()) k += std::string(num.size() < 10 ? 10 - num.size() : 0, '0') + num;
    num.clear();
  };
  for (size_t i = 24; i < 88 && r[i]; ++i) {
    const char c = char(std::toupper(r[i]));
    if (c >= '0' && c <= '9') { num += c; continue; }
    if (!((c >= 'A' && c <= 'Z') || c == ' ')) continue;
    flush(), k += c;
  }
  flush();
  return k;
}
// u's records replaced by recs (u's own ones in their order, then added ones): the added ones that have a name go among
// the named ones; a category list that would be longer than the header allows gets its new length (the game makes the
// lists with that many places)
Bytes waze_build(const Bytes& u, const std::vector<Bytes>& recs) {
  size_t first_blank = 0;
  while (first_blank < recs.size() && recs[first_blank][24]) ++first_blank;
  std::vector<Bytes> named(recs.begin(), recs.begin() + long(first_blank)), blank;
  for (size_t i = first_blank; i < recs.size(); ++i) {
    if (!recs[i][24]) {
      blank.push_back(recs[i]);
      continue;
    }
    const std::string k = waze_key(recs[i]);
    size_t at = named.size();
    while (at > 0 && waze_key(named[at - 1]) > k) --at;
    named.insert(named.begin() + long(at), recs[i]);
  }
  Bytes out = sub(u, 0, kWazeHead);
  put_le32(&out[4], uint32_t(recs.size()));
  for (size_t c = 0; c < kWazeCats; ++c) {
    size_t n = 0;
    auto count = [&](const std::vector<Bytes>& rs) {
      for (auto& r : rs) n += (r[8 * (c / 64) + (c % 64) / 8] >> (c % 8)) & 1;
    };
    count(named);
    if (c >= 119 && c <= 121) count(blank);  // (sub_828D6160: these three list the unnamed ones too)
    if (n > le16(&out[8 + 2 * c]) && n < 65535) put_le16(&out[8 + 2 * c], uint16_t(n));
  }
  for (auto& r : named) app(out, r);
  for (auto& r : blank) app(out, r);
  const size_t tail = kWazeHead + kWazeRec * waze_recs(u).size();
  if (tail < u.size()) app(out, u.data() + tail, u.size() - tail);
  return out;
}
std::set<uint32_t> waze_ids(const Bytes& misc_pac) {
  std::set<uint32_t> s;
  if (misc_pac.empty()) return s;
  const auto es = epk8_entries(misc_pac);
  const Bytes w = pac_get(misc_pac, es, "MOVS", "WAZE");
  for (auto& r : waze_recs(unpack_any(w))) s.insert(waze_id(r));
  return s;
}
std::set<uint32_t> prm_ids(const Bytes& m3_pac) {  // the move ids of the move database (part 0, sub 0)
  std::set<uint32_t> s;
  for (auto& [part, b] : pach_parse(pac_get(m3_pac, epk8_entries(m3_pac), "MDAT", "PRM")))
    if (part == 0)
      for (auto& [k, v] : pach_parse(unpack_any(b)))
        if (k == 0) {
          const Bytes rows = unpack_any(v);
          for (size_t i = 0; i + 40 <= rows.size(); i += 40) s.insert(be16(&rows[i]));
        }
  return s;
}
// PRM part 5 ("SMB", little-endian): u16 1 + u16 count after the tag, then 20-byte rows (u32 variant << 16 | move id,
// u16 first frame, u16 last frame, u16 15, u8 kind, u8 sub, u32 value (a reversal's move id, ...), u16 0, u16 row
// number), in move id order (the game searches them); row 0 first
struct Smb {
  Bytes head, tail;
  std::vector<Bytes> rows;
};
Smb smb_parse(const Bytes& u) {
  Smb s;
  const size_t n = (u.size() - 8) / 20;
  s.head = sub(u, 0, 8);
  for (size_t i = 0; i < n; ++i) s.rows.push_back(sub(u, 8 + 20 * i, 20));
  s.tail = sub(u, 8 + 20 * n, u.size());
  return s;
}
Bytes smb_write(Smb s) {
  for (size_t i = 0; i < s.rows.size(); ++i) put_le16(&s.rows[i][18], uint16_t(i));
  put_le16(&s.head[6], uint16_t(s.rows.size()));
  Bytes out = s.head;
  for (auto& r : s.rows) app(out, r);
  app(out, s.tail);
  return out;
}
uint16_t smb_id(const Bytes& r) { return uint16_t(le32(&r[0]) & 0xffff); }

// the pac groups that hold motions: the editor's and three a match reads
bool motion_group(const std::string& g) { return g == "ZMVM" || g == "ZMOT" || g == "ZMBS" || g == "CAV"; }
Bytes script_for(const Bytes& v, uint32_t from, uint32_t to);

// a mod's move ids renamed in one pac entry (WAZE records, PRM rows and SMB rows, motion banks, preview scripts)
Bytes rename_ids(const std::string& group, const std::string& name, const Bytes& v, const IdMap& m) {
  if (m.empty()) return v;
  if (group == "MOVS" && name == "WAZE") {
    Bytes u = unpack_any(v);
    const size_t n = waze_recs(u).size();
    for (size_t i = 0; i < n; ++i) {
      uint8_t* p = &u[kWazeHead + kWazeRec * i + kWazeId];
      if (m.count(le16(p))) put_le16(p, uint16_t(m.at(le16(p))));
    }
    return wrap_like(v, u);
  }
  if (group == "MDAT" && name == "PRM") {
    auto top = pach_parse(v);
    for (auto& [pid, pb] : top) {
      if (pid == 0) {
        const Bytes u0 = unpack_any(pb);
        auto subs = pach_parse(u0);
        for (auto& [k, sb] : subs) {
          const size_t rs = (k % 10 == 0) ? 40 : (k % 10 == 1) ? 28 : (k % 10 == 4) ? 12 : (k % 10 == 6) ? 32 : 0;
          if (!rs || (k != 0 && k != 1 && k != 4 && k != 6 && k != 10 && k != 11 && k != 14 && k != 16)) continue;
          Bytes s = unpack_any(sb);
          for (size_t i = 0; i + rs <= s.size(); i += rs) {
            const uint32_t id = k < 10 ? be16(&s[i]) : le16(&s[i]);
            if (!m.count(id)) continue;
            if (k % 10 == 0) {  // (the motion that goes on after it: in a pin or a hold the victim's own)
              const uint32_t next = k < 10 ? be16(&s[i + 20]) : le16(&s[i + 20]);
              if (m.count(next)) k < 10 ? put_be16(&s[i + 20], uint16_t(m.at(next))) : put_le16(&s[i + 20], uint16_t(m.at(next)));
            }
            if (k < 10)
              put_be16(&s[i], uint16_t(m.at(id)));
            else
              put_le16(&s[i], uint16_t(m.at(id)));
          }
          sb = wrap_like(sb, s);
        }
        pb = wrap_like(pb, pach_build(subs, pach_align(u0)));
      } else if (pid == 5) {
        const Bytes u5 = unpack_any(pb);
        if (!magic(u5, std::string("SMB\0", 4).c_str())) continue;
        Smb s = smb_parse(u5);
        for (auto& r : s.rows) {
          const uint32_t key = le32(&r[0]);
          if (m.count(key & 0xffff)) put_le32(&r[0], (key & 0xffff0000u) | m.at(key & 0xffff));
          if (m.count(le32(&r[12]))) put_le32(&r[12], m.at(le32(&r[12])));
        }
        std::stable_sort(s.rows.begin() + 1, s.rows.end(), [](const Bytes& a, const Bytes& b) { return smb_id(a) < smb_id(b); });
        pb = wrap_like(pb, smb_write(s));
      } else if (pid == 8) {
        Bytes u8 = unpack_any(pb);
        if (u8.size() < 8 || std::memcmp(u8.data(), "RTI", 4)) continue;
        std::vector<Bytes> rows;
        for (size_t i = 0; i < le32(&u8[4]) && 40 + 32 * i <= u8.size(); ++i) {
          rows.push_back(sub(u8, 8 + 32 * i, 32));
          if (m.count(le16(&rows.back()[0]))) put_le16(&rows.back()[0], uint16_t(m.at(le16(&rows.back()[0]))));
        }
        std::stable_sort(rows.begin(), rows.end(), [](const Bytes& a, const Bytes& b) { return le16(&a[0]) < le16(&b[0]); });
        u8.resize(8);
        for (auto& r : rows) app(u8, r);
        pb = wrap_like(pb, u8);
      }
    }
    return pach_build(top, pach_align(v));
  }
  if (group == "MTDA" && name == "WAZA") {  // preview scripts by move id, each names its motion
    const Bytes u = unpack_any(v);
    auto ps = pach_parse(u);
    bool any = false;
    for (auto& [id, b] : ps)
      if (m.count(id)) {
        if (Bytes t = script_for(b, id, m.at(id)); !t.empty()) b = t;
        id = m.at(id), any = true;
      }
    if (!any) return v;
    std::stable_sort(ps.begin(), ps.end(), [](auto& a, auto& b) { return a.first < b.first; });
    return wrap_like(v, pach_build(ps, pach_align(u)));
  }
  if (motion_group(group) && magic(v, "PACH")) {  // bank > phase (x) > move id > record
    auto banks = pach_parse(v);
    bool any = false;
    for (auto& [bk, bb] : banks) {
      if (!magic(bb, "PACH")) continue;
      auto xs = pach_parse(bb);
      bool bany = false;
      for (auto& [x, xb] : xs) {
        if (!magic(xb, "PACH")) continue;
        auto ids = pach_parse(xb);
        bool xany = false;
        for (auto& [id, r] : ids)
          if (m.count(id)) {
            // the record names its move at 0x4c ("50140", 2K14's "4206242062_def"): the new id there too (a renamed
            // record still named the old id: Bundy's Running Body Attack stood still, 2026-12-01)
            Bytes u = unpack_any(r);
            const std::string from = std::to_string(id), to = std::to_string(m.at(id));
            if (u.size() >= 0x70 && from.size() == to.size()) {
              for (size_t p = 0x4c; p + from.size() <= 0x70; ++p)
                if (std::equal(from.begin(), from.end(), u.begin() + long(p)))
                  std::copy(to.begin(), to.end(), u.begin() + long(p));
              r = wrap_like(r, u);
            }
            id = m.at(id), xany = true;
          }
        if (!xany) continue;
        std::stable_sort(ids.begin(), ids.end(), [](auto& a, auto& b) { return a.first < b.first; });
        xb = pach_build(ids, pach_align(xb));
        bany = true;
      }
      if (bany) bb = pach_build(xs, pach_align(bb)), any = true;
    }
    return any ? pach_build(banks, pach_align(v)) : v;
  }
  return v;
}

// ------------------------------------------------------------------------------------------------ merging
Bytes merge3(const Bytes* base, const Bytes& cur, const Bytes& mod, const std::string& ctx, int depth);

// PACH parts by id; the current order kept, new ids in front of the first larger one
Bytes merge_pach(const Bytes* base, const Bytes& cur, const Bytes& mod, const std::string& ctx, int depth) {
  std::map<uint32_t, Bytes> b, m;
  if (base)
    for (auto& [k, v] : pach_parse(*base)) b.emplace(k, v);
  for (auto& [k, v] : pach_parse(mod)) m.emplace(k, v);
  std::vector<std::pair<uint32_t, Bytes>> c = pach_parse(cur);
  // parts the mod removed (still the base's here)
  c.erase(std::remove_if(c.begin(), c.end(),
                         [&](const auto& p) { return b.count(p.first) && !m.count(p.first) && same(p.second, b[p.first]); }),
          c.end());
  for (auto& [k, v] : m) {
    auto ci = std::find_if(c.begin(), c.end(), [&](const auto& p) { return p.first == k; });
    auto bi = b.find(k);
    if (ci == c.end()) {
      if (bi != b.end() && same(bi->second, v)) continue;  // (removed by an earlier mod)
      auto at = std::find_if(c.begin(), c.end(), [&](const auto& p) { return p.first > k; });
      c.insert(at, {k, v});
      continue;
    }
    ci->second = merge3(bi == b.end() ? nullptr : &bi->second, ci->second, v, ctx + "/" + std::to_string(k), depth + 1);
  }
  return pach_build(c, pach_align(base ? *base : cur));
}

// a fixed-size record both mods changed: byte by byte against the base
Bytes merge_bytes(const Bytes& b, const Bytes& c, const Bytes& m, const std::string& ctx) {
  if (b.size() != c.size() || b.size() != m.size()) return m;
  Bytes out = c;
  bool clash = false;
  for (size_t i = 0; i < b.size(); ++i)
    if (m[i] != b[i]) {
      if (c[i] != b[i] && c[i] != m[i]) clash = true;
      out[i] = m[i];
    }
  if (clash) ++g_conflicts, say("  conflict %s: both mods changed the same bytes (the later mod's kept)", ctx.c_str());
  return out;
}

Bytes merge_waze(const Bytes* base, const Bytes& cur, const Bytes& mod) {
  const Bytes uc = unpack_any(cur), um = unpack_any(mod), ub = base ? unpack_any(*base) : Bytes();
  std::vector<Bytes> rc = waze_recs(uc);
  std::map<uint16_t, Bytes> rb;
  std::set<Bytes> own;  // (the game has two records under 40019: Dropkick 10, Middle Kick 2)
  for (auto& r : waze_recs(ub)) rb.emplace(waze_id(r), r), own.insert(r);
  int added = 0;
  for (auto& r : waze_recs(um)) {
    if (own.count(r)) continue;
    const uint16_t id = waze_id(r);
    auto ci = std::find_if(rc.begin(), rc.end(), [&](const Bytes& x) { return waze_id(x) == id; });
    auto bi = rb.find(id);
    if (ci == rc.end()) {
      rc.push_back(r), ++added;
    } else if (bi != rb.end()) {
      if (!same(bi->second, r)) *ci = merge_bytes(bi->second, *ci, r, "MOVS/WAZE move " + std::to_string(id));
    } else if (!same(*ci, r)) {
      ++g_conflicts, say("  conflict MOVS/WAZE: two new moves under id %u (the later mod's kept)", id);
      *ci = r;
    }
  }
  const Bytes out = waze_build(uc, rc);
  if (added) say("  WAZE: %d move records added", added);
  return wrap_like(cur, out);
}

Bytes merge_smb(const Bytes* base, const Bytes& cur, const Bytes& mod) {
  const Bytes uc = unpack_any(cur), um = unpack_any(mod), ub = base ? unpack_any(*base) : Bytes();
  Smb c = smb_parse(uc), m = smb_parse(um), b = ub.empty() ? Smb() : smb_parse(ub);
  auto rows_of = [](const Smb& s) {
    std::map<uint16_t, std::vector<Bytes>> r;
    for (size_t i = 1; i < s.rows.size(); ++i) r[smb_id(s.rows[i])].push_back(s.rows[i]);
    return r;
  };
  auto R = rows_of(c), M = rows_of(m), B = rows_of(b);
  auto eq = [](const std::vector<Bytes>& x, const std::vector<Bytes>& y) {  // (row numbers aside)
    if (x.size() != y.size()) return false;
    for (size_t i = 0; i < x.size(); ++i)
      if (!std::equal(x[i].begin(), x[i].begin() + 18, y[i].begin())) return false;
    return true;
  };
  for (auto& [id, rows] : M) {
    auto bi = B.find(id);
    if (bi != B.end() && eq(bi->second, rows)) continue;
    auto ci = R.find(id);
    if (ci != R.end() && !eq(ci->second, rows) && !(bi != B.end() && eq(ci->second, bi->second)))
      ++g_conflicts, say("  conflict MDAT/PRM SMB rows of move %u (the later mod's kept)", id);
    R[id] = rows;
  }
  for (auto& [id, rows] : B)
    if (!M.count(id) && R.count(id) && eq(R[id], rows)) R.erase(id);
  Smb out = c;
  out.rows.resize(c.rows.empty() ? 0 : 1);
  for (auto& [id, rows] : R)
    for (auto& r : rows) out.rows.push_back(r);
  return wrap_like(cur, smb_write(out));
}

// MDAT/PRM part 8 ("RTI", u32 count, 32-byte rows by move id): rows the mod adds or changes. (As a whole part a mod's copy of
// the game's rows would push out the ones a DLC or another mod adds.)
Bytes merge_rti(const Bytes* base, const Bytes& cur, const Bytes& mod) {
  auto rows = [](const Bytes& u) {
    std::map<uint32_t, Bytes> r;  // (id << 16 | variant: the order of the rows)
    for (size_t i = 0; u.size() >= 8 && i < le32(&u[4]) && 40 + 32 * i <= u.size(); ++i) {
      const uint32_t key = le32(&u[8 + 32 * i]);
      r[key << 16 | key >> 16] = sub(u, 8 + 32 * i, 32);
    }
    return r;
  };
  const Bytes uc = unpack_any(cur);
  auto c = rows(uc);
  const auto m = rows(unpack_any(mod)), b = base ? rows(unpack_any(*base)) : std::map<uint32_t, Bytes>();
  for (auto& [k, r] : m)
    if (const auto o = b.find(k); o == b.end() || o->second != r) c[k] = r;
  Bytes out = sub(uc, 0, 4);
  app_le32(out, uint32_t(c.size()));
  for (auto& [k, r] : c) app(out, r);
  return wrap_like(cur, out);
}

// MDAT/PRM part 0: a PACH of tables (big-endian subs 0-7, little-endian copies 10-17). Subs 0 (40-byte records), 1 (28),
// 4 (12) and 6 (32) are sorted by their first 4 bytes (move id u16, phase, role); sub 4's records point into sub 5, the
// timed events (4 bytes each): u32 start at 4, u16 count at 8. The starts count from the first event of the id's hundred,
// and the events lie in the order of the records, without gaps: the game (sub_821F86E0) takes a start of 0 as "where the
// record before this one ended". So a new move's events must go in at its record's place, and every later start of the
// hundred moves on. (newmoves.py and its copies appended them at the end of the hundred: with the Hardys' m3.pac the
// game read 5102 of its 12934 records' events from the wrong place, 1800 moves of everyone's from id 37420 up.
// 2026-12-28.) Such a table is read as it was meant (by hundreds) and always written without gaps.
//
// Sub 6's records (start frames, lengths, button windows) have five lists each in sub 7 (4-byte entries: code, parameter,
// u16 frame), their sizes at 4..8 - and no position at all: the game takes them one after the other. The tools copied the
// new moves' records without their lists, so every record after the first new one read a neighbour's lists: 3171 of the
// game's own 7198 with the Hardys' file (test25, 2026-12-28: 54043's victim began at frame 315 of 58). Such a file is
// told by its sizes (more entries named than there are): the records the game has as well are read without the new ones,
// and a new move gets its base's lists, the frames scaled like its timed events.
struct PrmRow {
  Bytes be, le, ev, evl;  // the record's two copies; subs 4 and 6: its events' / lists' two copies
  bool lost = false;      // (a new record whose lists are not in the file)
};
std::map<uint32_t, uint32_t> g_new_moves;  // the mods' new move ids (as renumbered) and the game's moves they were made from
size_t prm_entries(const Bytes& be) { return size_t(be[4]) + be[5] + be[6] + be[7] + be[8]; }  // (a sub 6 record's)
using PrmRows = std::map<uint32_t, PrmRow>;
PrmRows prm_rows(std::map<uint32_t, Bytes>& s, int k, size_t rs, const PrmRows* game = nullptr) {
  const Bytes &a = s[uint32_t(k)], &al = s[uint32_t(k + 10)], &e = s[k == 6 ? 7 : 5], &el = s[k == 6 ? 17 : 15];
  if (a.size() != al.size() || e.size() != el.size()) fail("PRM: table copies differ in size");
  PrmRows out;
  size_t cum = 0, segment = 0;
  uint32_t hundred = ~0u;
  bool lost = false;
  if (k == 6) {
    size_t all = 0, old = 0;
    for (size_t i = 0; i + rs <= a.size(); i += rs) {
      const size_t n = prm_entries(sub(a, i, rs));
      all += n;
      if (game && game->count(be32(&a[i]))) old += n;
    }
    lost = all * 4 != e.size();
    if (lost && old * 4 != e.size()) fail("PRM: the move lists do not match their records");
  }
  for (size_t i = 0; i + rs <= a.size(); i += rs) {
    PrmRow r{sub(a, i, rs), sub(al, i, rs), {}, {}};
    if (k == 6) {
      r.lost = lost && !game->count(be32(&a[i]));
      const size_t n = r.lost ? 0 : prm_entries(r.be);
      r.ev = sub(e, cum * 4, n * 4), r.evl = sub(el, cum * 4, n * 4);
      cum += n;
    }
    if (k == 4) {
      const uint32_t h = be16(&a[i]) / 100u;
      if (h != hundred) hundred = h, segment = cum;
      const size_t at = segment + be32(&a[i + 4]), n = be16(&a[i + 8]);
      if ((at + n) * 4 > e.size()) fail("PRM: event table out of range");
      r.ev = sub(e, at * 4, n * 4), r.evl = sub(el, at * 4, n * 4);
      cum += n;
    }
    out.emplace(be32(&a[i]), std::move(r));
  }
  return out;
}
void prm_store(std::map<uint32_t, Bytes>& s, int k, PrmRows& rows) {
  Bytes a, al, e, el;
  uint32_t hundred = ~0u, start = 0;
  for (auto& [key, r] : rows) {
    if (k == 4) {
      const uint32_t h = (key >> 16) / 100u, n = uint32_t(r.ev.size() / 4);
      if (h != hundred) hundred = h, start = 0;
      put_be32(&r.be[4], start), put_be16(&r.be[8], uint16_t(n));
      put_le32(&r.le[4], start), put_le16(&r.le[8], uint16_t(n));
      start += n;
      app(e, r.ev), app(el, r.evl);
    }
    if (k == 6) app(e, r.ev), app(el, r.evl);
    app(a, r.be), app(al, r.le);
  }
  s[uint32_t(k)] = a, s[uint32_t(k + 10)] = al;
  if (k == 4) s[5] = e, s[15] = el;
  if (k == 6) s[7] = e, s[17] = el;
}
// The lists of the mod's new sub 6 records that came without: their bases', the frames scaled as the move's timed events
// were (sub 4, mod b4 and game z4). Frames both wrestlers start from (codes 10-17, and 40-45 naming them for the partner)
// are scaled alike for both, or they would be out of step.
int prm_find_lists(PrmRows& b, const PrmRows& z, const PrmRows& b4, const PrmRows& z4) {
  auto last = [](const PrmRow& r) {
    uint32_t f = 0;
    for (size_t i = 0; i + 4 <= r.ev.size(); i += 4)
      if (const uint32_t v = be16(&r.ev[i + 2]); v != 0xFFFF) f = std::max(f, v);
    return f;
  };
  auto scale = [&](uint32_t key, uint32_t from) {  // (a role without events: the other's)
    for (uint32_t role : {key & 0xFFu, 0u, 1u}) {
      const auto n = b4.find((key & ~0xFFu) | role), o = z4.find((from << 16) | (key & 0xFF00u) | role);
      if (n == b4.end() || o == z4.end() || n->second.ev.size() != o->second.ev.size()) continue;
      const uint32_t x = last(n->second), y = last(o->second);
      if (x && y) return double(x) / y;
    }
    return 1.0;
  };
  int filled = 0;
  for (auto& [key, r] : b) {
    if (!r.lost) continue;
    uint32_t from = 0;
    if (const auto it = g_new_moves.find(key >> 16); it != g_new_moves.end()) from = it->second;
    auto fits = [&](uint32_t id) {
      const auto o = z.find((id << 16) | (key & 0xFFFFu));
      return o != z.end() && std::equal(r.be.begin() + 4, r.be.end(), o->second.be.begin() + 4) ? &o->second : nullptr;
    };
    const PrmRow* o = from ? fits(from) : nullptr;
    if (!o) {  // (not named in a moves.txt: the nearest move with the same record and the same timed events)
      const auto n = b4.find(key);
      uint32_t best = ~0u;
      for (const auto& [zk, zr] : z) {
        const uint32_t id = zk >> 16, d = id > (key >> 16) ? id - (key >> 16) : (key >> 16) - id;
        if (d >= best || (zk & 0xFFFF) != (key & 0xFFFF) || !fits(id)) continue;
        const auto e = z4.find(zk);
        if ((n == b4.end()) != (e == z4.end())) continue;
        if (n != b4.end()) {
          const Bytes &x = n->second.ev, &y = e->second.ev;
          bool codes = x.size() == y.size();
          for (size_t i = 0; codes && i < x.size(); i += 4) codes = x[i] == y[i] && x[i + 1] == y[i + 1];
          if (!codes) continue;
        }
        best = d, from = id, o = &zr;
      }
    }
    if (!o) {
      say("  PRM: no lists for new move %u", key >> 16);
      std::fill(r.be.begin() + 4, r.be.begin() + 9, uint8_t(0)), std::fill(r.le.begin() + 4, r.le.begin() + 9, uint8_t(0));
      continue;
    }
    const double own = scale(key, from), both = scale(key & ~0xFFu, from);
    r.ev = o->ev, r.evl = o->evl, r.lost = false, ++filled;
    for (size_t i = 0; i + 4 <= r.ev.size(); i += 4) {
      const uint8_t code = r.ev[i];
      const uint32_t f = be16(&r.ev[i + 2]);
      if (!f || f == 0xFFFF) continue;
      const double by = (code >= 10 && code <= 17) || (code >= 40 && code <= 45) ? both : own;
      const uint16_t v = uint16_t(std::max(1.0, std::floor(f * by + 0.5)));
      put_be16(&r.ev[i + 2], v), put_le16(&r.evl[i + 2], v);
    }
  }
  return filled;
}
// cur with the mod's new records, and those of the game's it changed; the other subs as whole parts
Bytes merge_prm0(const Bytes* base, const Bytes& cur, const Bytes& mod) {
  auto parts_of = [](const Bytes& p0) {
    std::map<uint32_t, Bytes> s;
    for (auto& [k, v] : pach_parse(unpack_any(p0))) s[k] = v;
    return s;
  };
  auto open = [](const std::map<uint32_t, Bytes>& raw) {
    std::map<uint32_t, Bytes> s;
    for (auto& [k, v] : raw) s[k] = unpack_any(v);
    return s;
  };
  std::map<uint32_t, Bytes> raw = parts_of(cur), rawm = parts_of(mod), rawz;
  if (base) rawz = parts_of(*base);
  auto A = open(raw), B = open(rawm), Z = open(rawz);
  const auto before = A;
  auto equal = [](const PrmRow& x, const PrmRow& y, int k) {
    if (k != 4) return x.be == y.be && x.ev == y.ev;
    return x.ev == y.ev && std::equal(x.be.begin() + 10, x.be.end(), y.be.begin() + 10);
  };
  const std::pair<int, size_t> RS[] = {{0, 40}, {1, 28}, {4, 12}, {6, 32}};
  int added = 0, changed = 0;
  std::set<uint32_t> done;
  PrmRows b4, z4;
  for (auto [k, rs] : RS) {
    PrmRows a = prm_rows(A, k, rs), z;
    if (base) z = prm_rows(Z, k, rs);
    PrmRows b = prm_rows(B, k, rs, &z);
    if (k == 4) b4 = b, z4 = z;
    if (k == 6)
      if (const int n = prm_find_lists(b, z, b4, z4)) say("  PRM: %d new records had no lists of their own: their bases'", n);
    for (auto& [key, r] : b) {
      auto zi = z.find(key);
      if (zi != z.end() && equal(zi->second, r, k)) continue;
      auto ai = a.find(key);
      if (ai == a.end()) {
        if (zi != z.end()) continue;  // (removed by an earlier mod)
        a.emplace(key, r), added += k == 0;
      } else if (!equal(ai->second, r, k)) {
        if (zi == z.end() || !equal(ai->second, zi->second, k))
          ++g_conflicts, say("  conflict MDAT/PRM table %d move %u (the later mod's kept)", k, key >> 16);
        ai->second = r, ++changed;
      }
    }
    prm_store(A, k, a);
    done.insert(uint32_t(k)), done.insert(uint32_t(k + 10));
  }
  done.insert(5), done.insert(15), done.insert(7), done.insert(17);
  if (added || changed) say("  PRM: %d move rows added, %d changed", added, changed);
  std::vector<std::pair<uint32_t, Bytes>> ps;
  for (auto& [k, v] : raw) {
    if (!done.count(k)) {
      const auto z = rawz.find(k);
      ps.emplace_back(k, rawm.count(k) ? merge3(z == rawz.end() ? nullptr : &z->second, v, rawm[k],
                                                "MDAT/PRM table " + std::to_string(k), 8) : v);
      continue;
    }
    const auto was = before.find(k);
    ps.emplace_back(k, was != before.end() && was->second == A[k] ? v
                       : A[k].empty() ? bpe_store_wrap(Bytes()) : bpe_compress_wrap(A[k]));
  }
  return wrap_like(cur, pach_build(ps, 16));
}

Bytes merge3(const Bytes* base, const Bytes& cur, const Bytes& mod, const std::string& ctx, int depth) {
  if (base && same(mod, *base)) return cur;
  if (same(cur, mod)) return cur;
  if (ctx == "MDAT/PRM/0") return merge_prm0(base, cur, mod);  // (also a first mod's: see its events)
  if (base && ctx != "MDAT/PRM" && same(cur, *base)) return mod;
  if (!base && cur.empty()) return mod;
  if (ctx == "MOVS/WAZE") return merge_waze(base, cur, mod);
  if (ctx == "MDAT/PRM/5") return merge_smb(base, cur, mod);
  if (ctx == "MDAT/PRM/8") return merge_rti(base, cur, mod);
  if (depth < 8) {
    if (magic(cur, "PACH") && magic(mod, "PACH") && (!base || magic(*base, "PACH")))
      return merge_pach(base, cur, mod, ctx, depth);
    if (packed(cur) && packed(mod) && (!base || packed(*base))) {
      const Bytes uc = unpack_any(cur), um = unpack_any(mod), ub = base ? unpack_any(*base) : Bytes();
      if (magic(uc, "PACH") && magic(um, "PACH") && (!base || magic(ub, "PACH")))
        return bpe_compress_wrap(merge_pach(base ? &ub : nullptr, uc, um, ctx, depth));
    }
  }
  ++g_conflicts;
  say("  conflict %s: the later mod's kept", ctx.c_str());
  return mod;
}

// a whole pac (EPK8), base = the game's (empty when the game has none); each mod's entries with its move ids renamed
Bytes merge_pac(const Bytes& base, const std::vector<Bytes>& mods, const std::vector<const IdMap*>& renames) {
  struct G {
    std::string tag;
    int kind;
    std::vector<std::string> names;
  };
  std::vector<G> groups;
  std::map<std::pair<std::string, std::string>, Bytes> cur, bm;
  auto group_of = [&](const std::string& tag, int kind) -> G& {
    for (auto& g : groups)
      if (g.tag == tag) return g;
    groups.push_back({tag, kind, {}});
    return groups.back();
  };
  if (!base.empty())
    for (const auto& e : epk8_entries(base)) {
      group_of(e.group, e.kind).names.push_back(e.name);
      cur[{e.group, e.name}] = bm[{e.group, e.name}] = sub(base, e.off, e.size);
    }
  for (size_t mi = 0; mi < mods.size(); ++mi) {
    const Bytes& d = mods[mi];
    for (const auto& e : epk8_entries(d)) {
      const auto k = std::make_pair(e.group, e.name);
      const Bytes v = rename_ids(e.group, e.name, sub(d, e.off, e.size), *renames[mi]);
      auto bi = bm.find(k);
      auto ci = cur.find(k);
      if (ci == cur.end()) {
        if (bi != bm.end()) continue;  // (removed by an earlier mod)
        group_of(e.group, e.kind).names.push_back(e.name);
        cur[k] = v;
        continue;
      }
      ci->second = merge3(bi == bm.end() ? nullptr : &bi->second, ci->second, v, e.group + "/" + e.name, 0);
    }
  }
  std::vector<PacGroup> out;
  for (auto& g : groups) {
    PacGroup pg{g.tag, g.kind, {}};
    for (auto& n : g.names)
      if (cur.count({g.tag, n})) pg.ents.emplace_back(n, cur[{g.tag, n}]);
    out.push_back(std::move(pg));
  }
  return epk8_write(out);
}

// a pac's one entry replaced, everything else as it is
Bytes with_entry(const Bytes& pac, const std::string& g, const std::string& n, const Bytes& blob) {
  std::vector<PacGroup> out;
  for (const auto& e : epk8_entries(pac)) {
    if (out.empty() || out.back().tag != e.group) out.push_back({e.group, e.kind, {}});
    out.back().ents.emplace_back(e.name, e.group == g && e.name == n ? blob : sub(pac, e.off, e.size));
  }
  return epk8_write(out);
}

// motion places of a pac set: (pac, group entry, bank) per move id
using Places = std::map<uint32_t, std::set<std::string>>;
void motion_places(const Bytes& pac, const std::string& tag, Places* by_id, std::map<std::string, std::set<uint32_t>>* by_place) {
  if (pac.empty()) return;
  for (const auto& e : epk8_entries(pac)) {
    if (e.group != "ZMVM") continue;
    const Bytes v = sub(pac, e.off, e.size);
    if (!magic(v, "PACH")) continue;
    for (auto& [bk, bb] : pach_parse(v)) {
      if (!magic(bb, "PACH")) continue;
      const std::string place = tag + "/" + e.name + "/" + std::to_string(bk);
      for (auto& [x, xb] : pach_parse(bb)) {
        if (!magic(xb, "PACH")) continue;
        for (auto& [id, r] : pach_parse(xb)) {
          if (by_id) (*by_id)[id].insert(place);
          if (by_place) (*by_place)[place].insert(id);
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ Wwise packages
struct Bank {
  std::vector<std::pair<std::string, Bytes>> chunks;             // in order (HIRC / DIDX / DATA rebuilt from below)
  std::vector<std::pair<uint32_t, std::pair<int, Bytes>>> objs;  // id -> (type, body incl. the id)
  std::vector<std::pair<uint32_t, Bytes>> media;                 // DIDX id -> data
};
Bank parse_bank(const Bytes& d) {
  Bank b;
  auto c = bnk_chunks(d);
  for (size_t p = 0; p + 8 <= d.size();) {
    const size_t ln = be32(&d[p + 4]);
    b.chunks.emplace_back(std::string(reinterpret_cast<const char*>(&d[p]), 4), sub(d, p + 8, ln));
    p += 8 + ln;
  }
  std::vector<std::pair<size_t, uint32_t>> order;
  auto H = hirc(d);
  for (auto& [id, o] : H) order.emplace_back(o.pos, id);
  std::sort(order.begin(), order.end());
  for (auto& [pos, id] : order) b.objs.push_back({id, {H[id].type, sub(d, pos + 5, H[id].len)}});
  if (c.count("DIDX") && c.count("DATA")) {
    const size_t s0 = c["DIDX"].first, ln0 = c["DIDX"].second, ds0 = c["DATA"].first;
    for (size_t i = 0; i < ln0 / 12; ++i)
      b.media.emplace_back(be32(&d[s0 + 12 * i]), sub(d, ds0 + be32(&d[s0 + 12 * i + 4]), be32(&d[s0 + 12 * i + 8])));
  }
  return b;
}
Bytes write_bank(const Bank& b) {
  Bytes didx, data, hc, out;
  for (auto& [id, m] : b.media) {
    pad_to(data, 16);
    app_be32(didx, id);
    app_be32(didx, uint32_t(data.size()));
    app_be32(didx, uint32_t(m.size()));
    app(data, m);
  }
  app_be32(hc, uint32_t(b.objs.size()));
  for (auto& [id, tb] : b.objs) {
    hc.push_back(uint8_t(tb.first));
    app_be32(hc, uint32_t(tb.second.size()));
    app(hc, tb.second);
  }
  for (auto& [tag, body0] : b.chunks) {
    const Bytes& body = tag == "HIRC" ? hc : tag == "DIDX" ? didx : tag == "DATA" ? data : body0;
    app(out, reinterpret_cast<const uint8_t*>(tag.data()), 4);
    app_be32(out, uint32_t(body.size()));
    app(out, body);
  }
  return out;
}

struct PckFile {
  FILE* f = nullptr;
  Pck pk;
  std::map<uint32_t, Bytes> banks;
};
PckFile open_pck(const std::string& path) {
  PckFile p;
  p.f = std::fopen(path.c_str(), "rb");
  if (!p.f) fail("can't read " + path);
  p.pk = read_pck_head(read_pck_head_bytes(p.f));
  for (auto& e : p.pk.banks) {
    Bytes b(e.size);
    fseeko(p.f, off_t(uint64_t(e.start) * e.blk), SEEK_SET);
    if (std::fread(b.data(), 1, b.size(), p.f) != b.size()) fail(path + ": bank cut short");
    p.banks[e.id] = b;
  }
  return p;
}

constexpr uint32_t kEvBank = 0xf4757ccf, kMuBank = 0x9a4847cb;

// music carriers of the game's package: sound id -> Play_MUS_<n> number (k14port's sound_of / carrier_ok)
std::map<uint32_t, int> carriers(const PckFile& base) {
  std::map<uint32_t, int> out;
  if (!base.banks.count(kEvBank) || !base.banks.count(kMuBank)) return out;
  const Bytes& ev = base.banks.at(kEvBank);
  const Bytes& mu = base.banks.at(kMuBank);
  auto E = hirc(ev), M = hirc(mu);
  for (int n = 1; n < 1000; ++n) {
    char nm[32];
    std::snprintf(nm, sizeof nm, "Play_MUS_%04d_0_0", n);
    auto it = E.find(fnv(nm));
    if (it == E.end() || it->second.len < 12) continue;
    auto at = E.find(be32(&ev[it->second.pos + 5 + 8]));
    if (at == E.end() || at->second.len < 10) continue;
    auto rt = M.find(be32(&ev[at->second.pos + 5 + 6]));
    if (rt == M.end()) continue;
    const uint8_t* rb = &mu[rt->second.pos + 5];
    for (size_t o = 0; o + 4 <= rt->second.len; ++o) {
      auto st = M.find(be32(rb + o));
      if (st != M.end() && st->second.type == 2) {
        if (st->second.len >= 28 && be32(&mu[st->second.pos + 5 + 8]) == 2 && !out.count(st->first)) out[st->first] = n;
        break;
      }
    }
  }
  return out;
}

// sound/*.pck; remaps[mod index] = {old carrier number -> new}. used_music: the Play_MUS numbers superstars use (the
// game's profiles, the mods' rosters): a carrier none uses is free, k14port's 519-578 first
void merge_pck(const std::string& base_path, const std::vector<std::string>& mod_paths, const std::string& out_path,
               const std::set<int>& used_music, std::map<size_t, std::map<int, int>>* remaps) {
  PckFile base = open_pck(base_path);
  std::vector<PckFile> mods;
  for (auto& p : mod_paths) mods.push_back(open_pck(p));
  const auto carrier = carriers(base);
  std::vector<std::pair<uint32_t, int>> spare;  // (sound, number), the preferred first
  for (int pass = 0; pass < 2; ++pass)
    for (auto& [sid, n] : carrier)
      if (((n >= 519 && n < 579) == (pass == 0)) && !used_music.count(n)) spare.emplace_back(sid, n);
  std::map<uint32_t, Bank> cur, bases;
  for (auto& [id, b] : base.banks) cur[id] = bases[id] = parse_bank(b);
  // the sounds any mod rewires (never handed out as free carriers)
  std::map<uint32_t, std::set<uint32_t>> changed_any;
  std::vector<std::map<uint32_t, Bank>> parsed(mods.size());
  for (size_t i = 0; i < mods.size(); ++i)
    for (auto& [id, b] : mods[i].banks)
      if (base.banks.count(id) && base.banks[id] != b) {
        parsed[i][id] = parse_bank(b);
        std::map<uint32_t, const Bytes*> bo;
        for (auto& [oid, tb] : bases[id].objs) bo[oid] = &tb.second;
        for (auto& [oid, tb] : parsed[i][id].objs)
          if (!bo.count(oid) || !same(*bo[oid], tb.second)) changed_any[id].insert(oid);
      }
  std::map<uint32_t, std::map<uint32_t, size_t>> claimed;  // bank -> object -> mod
  for (size_t i = 0; i < mods.size(); ++i)
    for (auto& [bid, mb] : parsed[i]) {
      std::map<uint32_t, Bytes> bo, bmedia;
      for (auto& [oid, tb] : bases[bid].objs) bo[oid] = tb.second;
      for (auto& [mid, m] : bases[bid].media) bmedia[mid] = m;
      Bank& cb = cur[bid];
      auto obj = [&](uint32_t oid) -> std::pair<int, Bytes>* {
        for (auto& o : cb.objs)
          if (o.first == oid) return &o.second;
        return nullptr;
      };
      std::set<uint32_t> drop;
      for (auto& [oid, tb] : mb.objs) {
        const bool in_base = bo.count(oid) > 0;
        if (in_base && same(bo[oid], tb.second)) continue;
        auto* co = obj(oid);
        if (!co) {
          cb.objs.push_back({oid, tb});
          continue;
        }
        if (same(co->second, tb.second)) continue;
        if (!claimed[bid].count(oid) || !in_base || same(co->second, bo[oid])) {
          co->second = tb.second;
          claimed[bid][oid] = i;
          continue;
        }
        // an earlier mod rewired this sound too: a music carrier's song moves to a free carrier. The mod's object: the
        // carrier's with (1, media, media) in place of its in-memory fields 8-27 (k14port's port_music)
        const Bytes& b0 = bo[oid];
        const Bytes& mo = tb.second;
        const bool shape = carrier.count(oid) && b0.size() >= 28 && mo.size() + 8 == b0.size() &&
                           std::equal(b0.begin(), b0.begin() + 4, mo.begin()) &&
                           std::equal(b0.begin() + 28, b0.end(), mo.begin() + 20);
        uint32_t to = 0;
        if (shape)
          for (auto& [sid, n] : spare)
            if (!claimed[bid].count(sid) && !changed_any[bid].count(sid) && bo.count(sid) && bo[sid].size() >= 28) {
              to = sid;
              break;
            }
        if (!to) {
          ++g_conflicts;
          say("  conflict music bank %08x sound %08x (carrier %d): no free carrier, the later mod's kept", bid, oid,
              carrier.count(oid) ? carrier.at(oid) : -1);
          co->second = mo;
          continue;
        }
        const Bytes& f0 = bo[to];
        Bytes nb(f0.begin(), f0.begin() + 4);
        app(nb, mo.data() + 4, 16);
        nb.insert(nb.end(), f0.begin() + 28, f0.end());
        obj(to)->second = nb;
        claimed[bid][to] = i;
        changed_any[bid].insert(to);
        drop.insert(be32(&f0[12]));
        (*remaps)[i][carrier.at(oid)] = carrier.at(to);
        say("  music carrier %d is an earlier mod's: this mod's song moves to %d", carrier.at(oid), carrier.at(to));
      }
      // media: what the mod dropped from the base, what it added
      std::set<uint32_t> mm;
      for (auto& [mid, m] : mb.media) mm.insert(mid);
      for (auto& [mid, m] : bmedia)
        if (!mm.count(mid)) drop.insert(mid);
      cb.media.erase(std::remove_if(cb.media.begin(), cb.media.end(), [&](const auto& x) { return drop.count(x.first) > 0; }),
                     cb.media.end());
      for (auto& [mid, m] : mb.media)
        if (!bmedia.count(mid) &&
            std::none_of(cb.media.begin(), cb.media.end(), [&](const auto& x) { return x.first == mid; }))
          cb.media.emplace_back(mid, m);
    }
  // streams: the base's, then the ones each mod added (data from that mod's file)
  struct Src {
    FILE* f;
    Pck::Ent e;
  };
  std::map<uint32_t, Src> streams;
  for (auto& e : base.pk.streams) streams[e.id] = {base.f, e};
  for (auto& m : mods)
    for (auto& e : m.pk.streams)
      if (!streams.count(e.id)) streams[e.id] = {m.f, e};
  std::map<uint32_t, Bytes> banks_out;
  for (auto& [id, b] : base.banks)
    banks_out[id] = std::any_of(parsed.begin(), parsed.end(), [&](auto& p) { return p.count(id) > 0; }) ? write_bank(cur[id]) : b;
  // layout: header, banks, streams (each at its block size)
  std::vector<Pck::Ent> be, se;
  for (auto& e : base.pk.banks) be.push_back({e.id, e.blk, uint32_t(banks_out[e.id].size()), 0, e.lang});
  for (auto& [id, s] : streams) se.push_back({id, s.e.blk, s.e.size, 0, s.e.lang});
  const Pck& pk = base.pk;
  const size_t bl = 4 + 20 * be.size(), sl = 4 + 20 * se.size();
  const size_t head_len = 28 + pk.ls + bl + sl + pk.es;
  uint64_t at = (head_len + 2047) / 2048 * 2048;
  for (auto* v : {&be, &se})
    for (auto& e : *v) {
      at = (at + e.blk - 1) / e.blk * e.blk;
      e.start = uint32_t(at / e.blk);
      at += e.size;
    }
  Bytes head = {'A', 'K', 'P', 'K'};
  app_be32(head, uint32_t(head_len - 8));
  for (uint32_t v : {pk.ver, uint32_t(pk.ls), uint32_t(bl), uint32_t(sl), uint32_t(pk.es)}) app_be32(head, v);
  app(head, pk.head.data() + 28, pk.ls);
  for (auto* v : {&be, &se}) {
    app_be32(head, uint32_t(v->size()));
    for (auto& e : *v)
      for (uint32_t x : {e.id, e.blk, e.size, e.start, e.lang}) app_be32(head, x);
  }
  const size_t ext_at = 28 + pk.ls + be32(&pk.head[16]) + be32(&pk.head[20]);
  app(head, pk.head.data() + ext_at, pk.es);
  const size_t slash = out_path.rfind('/');
  if (slash != std::string::npos) make_dirs(out_path.substr(0, slash));
  FILE* o = std::fopen(out_path.c_str(), "wb");
  if (!o) fail("can't write " + out_path);
  auto put = [&](uint64_t pos, const uint8_t* p, size_t n) {
    fseeko(o, off_t(pos), SEEK_SET);
    if (std::fwrite(p, 1, n, o) != n) fail("can't write " + out_path + " (disk full?)");
  };
  put(0, head.data(), head.size());
  for (auto& e : be) put(uint64_t(e.start) * e.blk, banks_out[e.id].data(), e.size);
  Bytes buf(1 << 20);
  size_t k = 0;
  for (auto& e : se) {
    const Src& s = streams[e.id];
    uint64_t from = uint64_t(s.e.start) * s.e.blk, to = uint64_t(e.start) * e.blk;
    for (uint64_t left = e.size; left;) {
      const size_t n = size_t(std::min<uint64_t>(left, buf.size()));
      fseeko(s.f, off_t(from), SEEK_SET);
      if (std::fread(buf.data(), 1, n, s.f) != n) fail("stream cut short in a music package");
      put(to, buf.data(), n);
      from += n, to += n, left -= n;
    }
    if (++k % 16 == 0) say("progress %d music", int(60 + 25 * k / se.size()));
  }
  std::fclose(o);
  std::fclose(base.f);
  for (auto& m : mods) std::fclose(m.f);
}

}  // namespace

// dlcdata/<pac>.bin (read by game/src/mod_dlc.cpp): "W13D", u32 kind (0: MDAT/PRM as stored, 1: MOVS/WAZE unpacked), u32
// size of the DLC's own data, u32 size of the merged data, u64 FNV-1a of the DLC's own data, the merged data
void write_dlcdata(const std::string& path, uint32_t kind, const Bytes& own, const Bytes& merged) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint8_t c : own) h = (h ^ c) * 0x100000001b3ull;
  Bytes b = {'W', '1', '3', 'D'};
  app_le32(b, kind);
  app_le32(b, uint32_t(own.size()));
  app_le32(b, uint32_t(merged.size()));
  app_le32(b, uint32_t(h));
  app_le32(b, uint32_t(h >> 32));
  app(b, merged);
  write_file(path, b);
}

int merge_main(int argc, char** argv) {
  std::string game, out;
  std::vector<std::string> mods;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--w13" && i + 1 < argc) game = argv[++i];
    else if (a == "--out" && i + 1 < argc) out = argv[++i];
    else mods.push_back(a);
  }
  if (game.empty() || out.empty() || mods.empty()) fail("usage: k14port --merge --w13 <dir> --out <dir> <mod dir>...");
  // the mods' files; which mods have each
  std::vector<std::map<std::string, std::string>> files(mods.size());
  std::map<std::string, std::vector<size_t>> who;
  std::string sig = std::string(kVersion) + "\n";
  for (size_t i = 0; i < mods.size(); ++i) {
    walk(mods[i], "", &files[i]);
    sig += mods[i] + "\n";
    for (auto& [lo, rel] : files[i]) {
      who[lo].push_back(i);
      sig += "  " + lo + " " + stamp(mods[i] + "/" + rel) + "\n";
    }
  }
  // the installed DLCs' copies of the move tables
  std::vector<std::pair<std::string, std::string>> dlc_m3, dlc_misc, dlc_mv;  // file name without ".pac", path
  {
    const std::string ud = game.substr(0, game.rfind('/')) + "/userdata";
    std::map<std::string, std::string> fs;
    if (is_dir(ud)) walk(ud, "", &fs);
    for (auto& [lo, rel] : fs) {
      const std::string n = lo.substr(lo.rfind('/') + 1);
      if (n.size() < 5 || n.substr(n.size() - 4) != ".pac" ||
          (lo.find("/pac/" + n) == std::string::npos && lo.find("/pac/menu/" + n) == std::string::npos))
        continue;
      auto* to = n.rfind("m3_dlc", 0) == 0 ? &dlc_m3 : n.rfind("misc_dlc", 0) == 0 ? &dlc_misc : n.rfind("mvmot_dlc", 0) == 0 ? &dlc_mv : nullptr;
      if (!to) continue;
      to->emplace_back(n.substr(0, n.size() - 4), ud + "/" + rel);
      sig += "dlc " + lo + " " + stamp(ud + "/" + rel) + "\n";
    }
  }
  std::string for_list;
  for (auto& m : mods) for_list += m.substr(m.rfind('/') + 1) + "\n";
  {
    const Bytes old = read_file_or_empty(out + "/sig.txt");
    if (std::string(old.begin(), old.end()) == sig && file_exists(out + "/for.txt")) {
      say("done 0");
      return 0;
    }
  }
  remove_tree(out);
  make_dirs(out);
  say("progress 1 comparing the mods");
  auto mod_file = [&](size_t i, const std::string& lo) { return mods[i] + "/" + files[i].at(lo); };
  auto is_move_pac = [](const std::string& lo) {
    return lo == "pac/misc.pac" || lo == "pac/m3.pac" || lo == "pac/menu/mvmot.pac" ||
           (lo.rfind("pac/mot", 0) == 0 && lo.size() > 4 && lo.substr(lo.size() - 4) == ".pac");
  };

  // new move ids: each mod's against the game's; a later mod's that an earlier one already uses get free ids
  const std::set<uint32_t> base_moves = waze_ids(file_exists(game_path(game, "pac/misc.pac"))
                                                     ? load_pac(read_file(game_path(game, "pac/misc.pac"))) : Bytes());
  std::vector<std::set<uint32_t>> new_moves(mods.size());
  std::set<uint32_t> used = base_moves;
  for (size_t i = 0; i < mods.size(); ++i)
    if (files[i].count("pac/misc.pac"))
      for (uint32_t id : waze_ids(load_pac(read_file(mod_file(i, "pac/misc.pac")))))
        if (!base_moves.count(id)) new_moves[i].insert(id), used.insert(id);
  std::set<uint32_t> dlc_moves;  // the DLCs' own new moves
  for (auto& [name, path] : dlc_misc)
    for (uint32_t id : waze_ids(load_pac(read_file(path))))
      if (!base_moves.empty() && !base_moves.count(id)) dlc_moves.insert(id), used.insert(id);
  // (3284 of the game's moves have rows in the move database but no record: their ids are not free either)
  if (std::any_of(mods.begin(), mods.end(), [&](const auto& m) { return !new_moves[size_t(&m - &mods[0])].empty(); })) {
    std::vector<std::string> m3s = {game_path(game, "pac/m3.pac")};
    for (auto& [name, path] : dlc_m3) m3s.push_back(path);
    for (size_t i = 0; i < mods.size(); ++i)
      if (files[i].count("pac/m3.pac")) m3s.push_back(mod_file(i, "pac/m3.pac"));
    for (auto& p : m3s)
      if (file_exists(p)) {
        const auto ids = prm_ids(load_pac(read_file(p)));
        used.insert(ids.begin(), ids.end());
      }
  }
  std::vector<IdMap> renames(mods.size());
  for (size_t i = 0; i < mods.size(); ++i)
    for (uint32_t id : new_moves[i]) {
      bool earlier = dlc_moves.count(id) > 0;
      for (size_t j = 0; j < i; ++j) earlier |= new_moves[j].count(id) > 0;
      if (!earlier) continue;
      uint32_t to = 0;
      for (uint32_t c = id / 100 * 100; c < id / 100 * 100 + 100 && !to; ++c)
        if (!used.count(c)) to = c;
      if (!to) {
        ++g_conflicts;
        say("  conflict: move id %u is another mod's or a DLC's new move and its hundred is full (the later mod's kept)", id);
        continue;
      }
      used.insert(to);
      renames[i][id] = to;
      say("  %s: new move %u is an earlier mod's or a DLC's id, now %u", mods[i].substr(mods[i].rfind('/') + 1).c_str(), id, to);
    }

  // merging: files two mods have, and the move pacs of a mod whose ids changed
  std::map<std::string, std::string> effective;  // pac (as the mods spell it) -> the file the game reads
  std::map<size_t, std::map<int, int>> remaps;
  int merged = 0;
  size_t step = 0;
  for (size_t i = 0; i < mods.size(); ++i)
    for (auto& l : lines_of(read_file_or_empty(mods[i] + "/moves.txt"))) {
      unsigned id = 0, from = 0;
      if (std::sscanf(l.c_str(), "%u %u", &id, &from) == 2) g_new_moves[renames[i].count(id) ? renames[i].at(id) : id] = from;
    }
  const IdMap none;
  for (auto& [lo, idx] : who) {
    const std::string rel = files[idx.back()].at(lo);
    const bool is_pac = lo.size() > 4 && lo.substr(lo.size() - 4) == ".pac";
    const bool is_pck = lo.size() > 4 && lo.substr(lo.size() - 4) == ".pck";
    if (is_pac && lo.rfind("pac/", 0) == 0) effective[rel] = mod_file(idx.back(), lo);
    bool renamed = false;
    for (size_t i : idx) renamed |= !renames[i].empty();
    ++step;
    if (lo.rfind("plist360", 0) == 0 || lo == "roster.txt" || lo == "moves.txt") continue;
    // (one mod's m3.pac too: its events may lie where the game does not look, merge_prm0)
    if (is_pac && (idx.size() > 1 || (renamed && is_move_pac(lo)) || lo == "pac/m3.pac")) {
      say("progress %d %s", int(5 + 50 * step / std::max<size_t>(1, who.size())), rel.c_str());
      say("merging %s (%zu mod(s))", rel.c_str(), idx.size());
      const std::string gp = game_path(game, rel);
      const Bytes base = file_exists(gp) ? load_pac(read_file(gp)) : Bytes();
      std::vector<Bytes> ms;
      std::vector<const IdMap*> rn;
      for (size_t i : idx) ms.push_back(load_pac(read_file(mod_file(i, lo)))), rn.push_back(is_move_pac(lo) ? &renames[i] : &none);
      write_file(out + "/" + rel, merge_pac(base, ms, rn));
      if (lo.rfind("pac/", 0) == 0) effective[rel] = out + "/" + rel;
      ++merged;
    } else if (is_pck && idx.size() > 1) {
      say("progress 60 %s", rel.c_str());
      say("merging %s (%zu mods)", rel.c_str(), idx.size());
      std::vector<std::string> ps;
      for (size_t i : idx) ps.push_back(mod_file(i, lo));
      // the music numbers in use: the game's superstar profiles (both entrance slots) and every mod's roster.txt
      // (DLC superstars: userdata/.../pac/ch/chEtc_dlc*.pac next to the game folder, and in the mods)
      std::set<int> used_music;
      std::vector<std::string> etcs = {game_path(game, "pac/ch/chEtc.pac")};
      {
        const std::string ud = game.substr(0, game.rfind('/')) + "/userdata";
        std::map<std::string, std::string> fs;
        if (is_dir(ud)) walk(ud, "", &fs);
        for (auto& [lo, rel] : fs)
          if (lo.find("pac/ch/chetc") != std::string::npos) etcs.push_back(ud + "/" + rel);
        for (size_t i = 0; i < mods.size(); ++i)
          for (auto& [lo, rel] : files[i])
            if (lo.find("pac/ch/chetc") != std::string::npos) etcs.push_back(mods[i] + "/" + rel);
      }
      for (const auto& etc : etcs) {
        if (!file_exists(etc)) continue;
        const Bytes d = load_pac(read_file(etc));
        const Bytes pro = pac_get(d, epk8_entries(d), "CHAR", "PRO");
        if (magic(pro, "PACH"))
          for (auto& [cid, b] : pach_parse(pro)) {
            const Bytes r = unpack_any(b);
            for (size_t o : {size_t(0x240), size_t(0x24c)})
              if (o + 2 <= r.size()) used_music.insert(le16(&r[o]));
          }
      }
      for (size_t i = 0; i < mods.size(); ++i)
        for (auto& l : lines_of(read_file_or_empty(mods[i] + "/roster.txt"))) {
          if (l.empty() || l[0] == '#') continue;
          auto f = split(l, '|');
          if (f.size() > 6) used_music.insert(std::atoi(f[6].c_str()));
        }
      std::map<size_t, std::map<int, int>> rm;
      merge_pck(game_path(game, rel), ps, out + "/" + rel, used_music, &rm);
      for (auto& [j, m] : rm) remaps[idx[j]].insert(m.begin(), m.end());
      ++merged;
    } else if (idx.size() > 1) {
      say("both have %s: the later mod's is used", rel.c_str());
    }
  }

  // the DLCs' copies of the move tables with the mods' changes
  int dlc_files = 0;
  auto merge_dlc = [&](const std::string& lo, const std::string& group, const std::string& name, uint32_t kind,
                       const std::vector<std::pair<std::string, std::string>>& dlcs) {
    if (dlcs.empty() || !who.count(lo)) return;
    const std::string gp = game_path(game, lo);
    if (!file_exists(gp)) return;
    auto entry = [&](const std::string& path) {
      const Bytes d = load_pac(read_file(path));
      return pac_get(d, epk8_entries(d), group, name);
    };
    const Bytes base = entry(gp);
    std::vector<Bytes> ms;
    for (size_t i : who[lo]) ms.push_back(rename_ids(group, name, entry(mod_file(i, lo)), renames[i]));
    for (auto& [file, path] : dlcs) {
      say("progress 85 %s", file.c_str());
      say("merging the mods into the DLC's %s.pac", file.c_str());
      const Bytes own = entry(path);
      if (own.empty()) continue;
      Bytes cur = own;
      for (auto& m : ms)
        if (!m.empty()) cur = merge3(base.empty() ? nullptr : &base, cur, m, group + "/" + name, 0);
      if (same(cur, own)) continue;
      const bool unpacked = kind != 0;
      write_dlcdata(out + "/dlcdata/" + file + ".bin", kind, unpacked ? unpack_any(own) : own, unpacked ? unpack_any(cur) : cur);
      ++dlc_files;
    }
  };
  merge_dlc("pac/m3.pac", "MDAT", "PRM", 0, dlc_m3);
  // Without a DLC the game reads m3.pac itself, into a buffer of 0x120000 bytes. A larger move database goes the DLC's way:
  // the game reads its own and mod_dlc.cpp puts the merged one in its place.
  if (who.count("pac/m3.pac")) {
    const std::string rel = files[who["pac/m3.pac"].back()].at("pac/m3.pac"), gp = game_path(game, "pac/m3.pac");
    const Bytes d = load_pac(read_file(effective.at(rel))), p = pac_get(d, epk8_entries(d), "MDAT", "PRM");
    if (p.size() > 0x120000 && file_exists(gp)) {
      const Bytes g = load_pac(read_file(gp)), own = pac_get(g, epk8_entries(g), "MDAT", "PRM");
      write_dlcdata(out + "/dlcdata/m3.bin", 0, own, p);
      write_file(out + "/" + rel, with_entry(d, "MDAT", "PRM", own));
      say("  move database of %zu bytes: handed over in the game", p.size());
      ++dlc_files;
    }
  }
  merge_dlc("pac/misc.pac", "MOVS", "WAZE", 1, dlc_misc);
  // (the move-set editor's preview scripts: without a new move's, its preview is an empty ring - test28)
  merge_dlc("pac/menu/mvmot.pac", "MTDA", "WAZA", 2, dlc_mv);

  // moves.txt: the renamed moves' lines, and a line for every new move no mod declares
  say("progress 88 move lists");
  std::string moves_txt = "# modmerge: <new move id> <base move id> (mod_moves.cpp)\n";
  std::set<uint32_t> declared;
  for (size_t i = 0; i < mods.size(); ++i)
    for (auto& l : lines_of(read_file_or_empty(mods[i] + "/moves.txt"))) {
      if (l.empty() || l[0] == '#') continue;
      const uint32_t id = uint32_t(std::atoi(l.c_str()));
      const auto it = renames[i].find(id);
      if (it == renames[i].end()) {
        declared.insert(id);
        continue;
      }
      const size_t sp = l.find(' ');
      moves_txt += std::to_string(it->second) + (sp == std::string::npos ? "" : l.substr(sp)) + "\n";
      declared.insert(it->second);
    }
  int generated = 0;
  {
    Places places;                                         // a new move's motion places (merged / the mods' pacs)
    std::map<std::string, std::set<uint32_t>> base_at;     // the game's ids per place
    std::set<std::string> pacs;
    for (auto& [lo, idx] : who)
      if (lo.rfind("pac/mot", 0) == 0) pacs.insert(lo);
    bool need = false;
    for (size_t i = 0; i < mods.size(); ++i)
      for (uint32_t id : new_moves[i]) need |= !declared.count(renames[i].count(id) ? renames[i].at(id) : id);
    if (need)
      for (auto& lo : pacs) {
        const std::string rel = files[who[lo].back()].at(lo);
        motion_places(load_pac(read_file(effective.count(rel) ? effective[rel] : mod_file(who[lo].back(), lo))), lo, &places, nullptr);
        const std::string gp = game_path(game, rel);
        if (file_exists(gp)) motion_places(load_pac(read_file(gp)), lo, nullptr, &base_at);
      }
    for (size_t i = 0; i < mods.size() && need; ++i)
      for (uint32_t id0 : new_moves[i]) {
        const uint32_t id = renames[i].count(id0) ? renames[i].at(id0) : id0;
        if (declared.count(id) || !places.count(id)) continue;
        std::set<uint32_t> cands;
        bool first = true;
        for (auto& pl : places[id]) {
          std::set<uint32_t> here;
          for (uint32_t b : base_at[pl])
            if (base_moves.count(b) && (first || cands.count(b))) here.insert(b);
          cands = here;
          first = false;
        }
        uint32_t best = 0;
        for (uint32_t b : cands)
          if (!best || (b / 100 == id / 100) > (best / 100 == id / 100) ||
              ((b / 100 == id / 100) == (best / 100 == id / 100) && (b > id ? b - id : id - b) < (best > id ? best - id : id - best)))
            best = b;
        moves_txt += best ? std::to_string(id) + " " + std::to_string(best) + "  # generated\n" : std::to_string(id) + "  # generated, everywhere\n";
        declared.insert(id);
        ++generated;
      }
  }
  if (generated) say("  moves.txt: %d line(s) for new moves no mod declares", generated);
  write_file(out + "/moves.txt", Bytes(moves_txt.begin(), moves_txt.end()));

  // roster.txt: the lines of superstars whose music carrier or move ids changed (fields 7 and 9)
  std::string roster = "# modmerge: superstars of mods whose music carriers or move ids changed (a later line wins)\n";
  int roster_lines = 0;
  for (size_t i = 0; i < mods.size(); ++i) {
    const auto& rm = remaps[i];
    if (rm.empty() && renames[i].empty()) continue;
    for (auto& l : lines_of(read_file_or_empty(mods[i] + "/roster.txt"))) {
      if (l.empty() || l[0] == '#' || l.find('|') == std::string::npos) continue;
      auto f = split(l, '|');
      bool changed = false;
      if (f.size() > 6 && rm.count(std::atoi(f[6].c_str()))) f[6] = std::to_string(rm.at(std::atoi(f[6].c_str()))), changed = true;
      if (f.size() > 8 && !renames[i].empty()) {
        auto pairs = split(f[8], ',');
        for (auto& p : pairs) {
          const size_t c = p.find(':');
          if (c == std::string::npos) continue;
          const uint32_t v = uint32_t(std::strtoul(p.substr(c + 1).c_str(), nullptr, 16));
          if (!renames[i].count(v)) continue;
          char hx[16];
          std::snprintf(hx, sizeof hx, "%x", renames[i].at(v));
          p = p.substr(0, c + 1) + hx;
          changed = true;
        }
        std::string j;
        for (size_t k = 0; k < pairs.size(); ++k) j += (k ? "," : "") + pairs[k];
        f[8] = j;
      }
      if (!changed) continue;
      std::string nl;
      for (size_t k = 0; k < f.size(); ++k) nl += (k ? "|" : "") + f[k];
      roster += nl + "\n";
      ++roster_lines;
    }
  }
  if (roster_lines) write_file(out + "/roster.txt", Bytes(roster.begin(), roster.end()));

  // plist360 (+ 4x3): the game's, with every pac the mods provide (when two mods have pacs or one was rewritten)
  if (merged) {
    say("progress 92 pac lists");
    for (const char* suffix : {"", "_4x3"}) {
      const std::string dfile = game_path(game, std::string("plist360") + suffix + ".def"),
                        afile = game_path(game, std::string("plist360") + suffix + ".arc");
      if (!file_exists(dfile) || !file_exists(afile)) continue;
      const std::string odef = out + "/plist360" + suffix + ".def", oarc = out + "/plist360" + suffix + ".arc";
      if (!copy_file(dfile, odef) || !copy_file(afile, oarc)) fail("can't copy the pac lists");
      for (auto& [rel, path] : effective) {
        std::string pac = rel;
        std::replace(pac.begin(), pac.end(), '/', '\\');
        const Bytes d = read_file(path);
        if (plist_lists(odef, pac))
          plist_replace(odef, oarc, pac, d, oarc);
        else
          plist_add(odef, oarc, pac, d, odef, oarc);
      }
    }
  }
  write_file(out + "/sig.txt", Bytes(sig.begin(), sig.end()));
  write_file(out + "/for.txt", Bytes(for_list.begin(), for_list.end()));
  say("progress 100 done");
  say("merged %d file(s), %d move id(s) renumbered, %d moves.txt line(s) generated, %d conflict(s)", merged,
      int(std::accumulate(renames.begin(), renames.end(), size_t(0), [](size_t a, const IdMap& m) { return a + m.size(); })),
      generated, g_conflicts);
  if (dlc_files) say("%d DLC move table(s) merged", dlc_files);
  say("done %d", merged + generated + roster_lines + dlc_files);
  return 0;
}

// ------------------------------------------------------------------------------------------------ WWE 2K14's own moves
// The importer's superstars use moves WWE '13 does not have. Both games keep moves in the same formats under the same ids
// (tools/pac/newmoves.py), so such a move is taken over whole: its motion pair, its rows in the move database (PRM
// subs 0 1 4 6 with their events and lists, SMB, RTI), its move record, and a preview script made from its base's.
//
// The base is the WWE '13 move of the same hundred nearest to it. The motion goes exactly where the base's is (every pac, group and
// bank: one move's motion lies in several, each read in another situation), which is what let the converted SvR moves play
// in matches (test25 / 26), and moves.txt names the base for the game (mod_moves.cpp).
//
// Taken only when it is sure to fit, or the superstar keeps the copied one's move in that field:
// - both records of the pair are there and fit a match's buffers (35,840 / 133,120 bytes, unpacked there without a check);
// - the small record's track templates (tables in the game's code, by number) are proven the same: a move both games have,
//   with that number, has the same record in both.
namespace {

constexpr size_t kEvenSlot = 35840, kOddSlot = 133120;

bool motion_pac(const std::string& lo) {
  return lo.size() == 9 && lo.rfind("mot", 0) == 0 && lo.substr(5) == ".pac" && std::isdigit(uint8_t(lo[3])) &&
         std::isdigit(uint8_t(lo[4]));
}
// every motion record of a pac: fn(place, slot, id, packed record)
template <class F>
void each_motion(const Bytes& pac, const std::string& tag, F fn) {
  for (const auto& e : epk8_entries(pac)) {
    if (!motion_group(e.group)) continue;
    const Bytes v = sub(pac, e.off, e.size);
    if (!magic(v, "PACH")) continue;
    for (auto& [bk, bb] : pach_parse(v)) {
      if (!magic(bb, "PACH")) continue;
      const std::string place = tag + "/" + e.group + "/" + e.name + "/" + std::to_string(bk);
      for (auto& [x, xb] : pach_parse(bb)) {
        if (!magic(xb, "PACH")) continue;
        for (auto& [id, r] : pach_parse(xb)) fn(place, x, id, r);
      }
    }
  }
}
// The numbers of the track templates an unpacked record uses (parts in the "indirect" form: byte 1 bit 1, u16 number at
// 2 of the motion); false: not a motion record as we know them.
bool motion_templates(const Bytes& u, std::set<uint32_t>* t) {
  if (u.size() < 0x98) return false;
  const uint32_t first = be32(&u[12]), n = be32(&u[0x48]);
  if (!n || n > 64 || 0x70 + 40 * size_t(n) > u.size() || first > u.size()) return false;
  for (uint32_t k = 0; k < n; ++k) {
    const size_t at = size_t(first) + be32(&u[0x70 + 40 * k + 36]);
    if (at + 16 > u.size() || std::memcmp(&u[at], "YANM", 4) != 0) return false;
    if (u[at + 9] & 2) t->insert(be16(&u[at + 10]));
  }
  return true;
}
std::map<uint32_t, Bytes> prm_open(const Bytes& part0) {
  std::map<uint32_t, Bytes> s;
  for (auto& [k, v] : pach_parse(unpack_any(part0))) s[k] = unpack_any(v);
  return s;
}
const Bytes* part_of(const std::vector<std::pair<uint32_t, Bytes>>& top, uint32_t id) {
  for (auto& [k, v] : top)
    if (k == id) return &v;
  return nullptr;
}
std::map<uint32_t, std::vector<Bytes>> smb_rows(const Smb& s) {
  std::map<uint32_t, std::vector<Bytes>> r;
  for (size_t i = 1; i < s.rows.size(); ++i) r[smb_id(s.rows[i])].push_back(s.rows[i]);
  return r;
}
// a preview script (packed PACH {0: packed text}, lines "frame,actor,command,args") with one motion id for another
Bytes script_for(const Bytes& v, uint32_t from, uint32_t to) {
  auto ps = pach_parse(unpack_any(v));
  if (ps.empty()) return {};
  const Bytes u = unpack_any(ps[0].second);
  std::string text(u.begin(), u.end()), out;
  size_t a = 0;
  while (a <= text.size()) {
    size_t b = text.find('\r', a);
    if (b == std::string::npos) b = text.size();
    auto f = split(text.substr(a, b - a), ',');
    if (f.size() > 3 && (f[2] == "motn" || f[2] == "motd") && f[3] == std::to_string(from)) f[3] = std::to_string(to);
    for (size_t i = 0; i < f.size(); ++i) out += (i ? "," : "") + f[i];
    if (b < text.size()) out += '\r';
    a = b + 1;
  }
  ps[0].second = bpe_compress_wrap(Bytes(out.begin(), out.end()));
  return bpe_compress_wrap(pach_build(ps, 4));
}

}  // namespace

// wanted: the move ids the superstars' 2K14 movesets name. Returns those the ported superstars may use: WWE '13's own
// and the ones taken over (the changed pacs, moves.txt and moves_report.txt are written to out; pacs: their names).
std::set<uint32_t> port_k14_moves(const std::string& game, Iso& iso, const std::string& out, const std::set<uint32_t>& wanted,
                                  std::vector<std::string>* pacs, const std::function<void(int, const std::string&)>& progress) {
  std::set<uint32_t> usable;
  std::string report = "# moves of the ported superstars' WWE 2K14 movesets (k14port)\n";
  auto note = [&](const std::string& s) { report += s + "\n", say("  %s", s.c_str()); };
  auto k14 = [&](const std::string& rel) {
    const Bytes raw = iso.file(rel);
    return raw.empty() ? raw : load_pac(raw);
  };
  auto w13 = [&](const std::string& rel) { return load_pac(read_file(game_path(game, rel))); };

  // ---- the move tables of both games
  progress(0, "move tables");
  const Bytes misc = w13("pac/misc.pac"), m3 = w13("pac/m3.pac");
  const Bytes waze = pac_get(misc, epk8_entries(misc), "MOVS", "WAZE"), prm = pac_get(m3, epk8_entries(m3), "MDAT", "PRM");
  std::map<uint32_t, Bytes> names13, names14;
  std::vector<Bytes> recs = waze_recs(unpack_any(waze));
  for (auto& r : recs) names13.emplace(waze_id(r), r);
  for (const char* rel : {"pac/createmode.pac", "pac/misc.pac"}) {
    if (!names14.empty()) break;
    const Bytes d = k14(rel);
    if (d.empty()) continue;
    for (auto& r : waze_recs(unpack_any(pac_get(d, epk8_entries(d), "MOVS", "WAZE")))) names14.emplace(waze_id(r), r);
  }
  const Bytes m314 = k14("pac/m3.pac");
  if (names14.empty() || m314.empty()) fail("the disc's move tables were not found");
  auto top = pach_parse(prm);
  const auto top14 = pach_parse(pac_get(m314, epk8_entries(m314), "MDAT", "PRM"));
  if (!part_of(top, 0) || !part_of(top14, 0)) fail("no move database");
  auto A = prm_open(*part_of(top, 0));
  auto B = prm_open(*part_of(top14, 0));
  const std::pair<int, size_t> RS[] = {{0, 40}, {1, 28}, {4, 12}, {6, 32}};
  std::map<int, PrmRows> a, b;
  bool own_lists = true;
  for (auto [k, rs] : RS) {
    const Bytes &t = B[uint32_t(k)], &tl = B[uint32_t(k + 10)];
    if (t.empty() || t.size() % rs || t.size() != tl.size()) fail("the disc's move table " + std::to_string(k) + " has another form");
    for (size_t i = 0; i < t.size(); i += rs)
      if (be16(&t[i]) != le16(&tl[i]) || (i && be32(&t[i]) <= be32(&t[i - rs])))
        fail("the disc's move table " + std::to_string(k) + " has another form");
    a[k] = prm_rows(A, k, rs);
    if (k == 6) {
      size_t n = 0;
      for (size_t i = 0; i < t.size(); i += rs) n += prm_entries(sub(t, i, rs));
      own_lists = n * 4 == B[7].size() && B[7].size() == B[17].size();
      if (!own_lists) {  // (then the bases' lists, as for the converted moves)
        note("the disc's move lists do not match their records");
        const PrmRows none;
        for (size_t i = 0; i < t.size(); i += rs) b[k].emplace(be32(&t[i]), PrmRow{sub(t, i, rs), sub(tl, i, rs), {}, {}, true});
        continue;
      }
    }
    b[k] = prm_rows(B, k, rs);
    size_t both = 0, equal = 0;
    for (auto& [key, r] : b[k])
      if (const auto o = a[k].find(key); o != a[k].end())
        ++both, equal += k == 4 ? r.ev == o->second.ev : r.be == o->second.be && r.ev == o->second.ev;
    note("table " + std::to_string(k) + ": " + std::to_string(b[k].size()) + " records, " + std::to_string(both) + " in both games, " +
         std::to_string(equal) + " of them equal");
  }
  std::set<uint32_t> rows13, rows14;
  for (auto& [key, r] : a[0]) rows13.insert(key >> 16);
  for (auto& [key, r] : b[0]) rows14.insert(key >> 16);

  // ---- WWE '13's motions: where each move is, and its small record
  std::vector<std::string> mots;
  for (const auto& n : list_dir(game_path(game, "pac")))
    if (motion_pac(lower(n))) mots.push_back(lower(n));
  std::sort(mots.begin(), mots.end());
  Places places;
  std::map<uint32_t, Bytes> small13;
  for (size_t i = 0; i < mots.size(); ++i) {
    progress(int(5 + 25 * i / mots.size()), "WWE '13 motions " + mots[i]);
    each_motion(w13("pac/" + mots[i]), mots[i], [&](const std::string& pl, uint32_t, uint32_t id, const Bytes& r) {
      places[id].insert(pl);
      if (magic(r, "BPE ") && !small13.count(id)) small13.emplace(id, r);
    });
  }
  std::set<uint32_t> todo;
  size_t other = 0;
  for (uint32_t id : wanted) {
    if (rows13.count(id) && places.count(id) && names13.count(id))
      usable.insert(id);  // (WWE '13 has it, only none of its own superstars does it)
    else if (rows13.count(id) || places.count(id) || names13.count(id))
      ++other;  // (half there: a number WWE '13 uses for something else)
    else
      todo.insert(id);
  }
  note(std::to_string(wanted.size()) + " moves no WWE '13 superstar does: " + std::to_string(usable.size()) + " are in WWE '13, " +
       std::to_string(todo.size()) + " are not, " + std::to_string(other) + " only in part");

  // ---- 2K14's motions
  struct Pair { Bytes small, full; };
  std::map<uint32_t, Pair> motion;
  std::map<uint32_t, std::pair<size_t, size_t>> proof;  // template number -> records in both games: all, equal
  std::vector<std::string> mots14;
  for (const auto& n : iso.list("pac"))
    if (motion_pac(lower(n))) mots14.push_back(n);
  std::sort(mots14.begin(), mots14.end());
  std::set<uint32_t> compared;
  for (size_t i = 0; i < mots14.size() && !todo.empty(); ++i) {
    progress(int(30 + 25 * i / mots14.size()), "WWE 2K14 motions " + mots14[i]);
    each_motion(k14("pac/" + mots14[i]), lower(mots14[i]), [&](const std::string&, uint32_t, uint32_t id, const Bytes& r) {
      const bool small = magic(r, "BPE ");
      if (!small && !magic(r, "ZLIB")) return;
      if (todo.count(id)) {
        Bytes& to = small ? motion[id].small : motion[id].full;
        if (to.empty()) to = r;
      } else if (small && small13.count(id) && compared.insert(id).second) {
        const Bytes u = unpack_any(r), v = unpack_any(small13[id]);
        std::set<uint32_t> t;
        if (!motion_templates(u, &t)) return;
        for (uint32_t n : t) ++proof[n].first, proof[n].second += same(u, v);
      }
    });
  }
  small13.clear();
  for (auto& [n, p] : proof)
    note("track template " + std::to_string(n) + ": " + std::to_string(p.second) + " of " + std::to_string(p.first) + " records equal");

  // ---- which moves can be taken over, and their bases
  std::map<uint32_t, uint32_t> base_of;
  std::map<std::string, size_t> skipped;
  auto name_of = [&](uint32_t id) {
    const Bytes& r = names14.at(id);
    std::string s;
    for (size_t i = 24; i < 88 && r[i]; ++i) s += r[i] >= 32 && r[i] < 127 ? char(r[i]) : '?';
    return s;
  };
  auto roles = [](const PrmRows& t, uint32_t id) {  // the (phase, role) keys of a move
    std::set<uint32_t> s;
    for (auto i = t.lower_bound(id << 16); i != t.end() && i->first >> 16 == id; ++i) s.insert(i->first & 0xffff);
    return s;
  };
  for (uint32_t id : todo) {
    std::string why;
    const auto m = motion.find(id);
    std::set<uint32_t> t, t2;
    if (!names14.count(id) || !rows14.count(id)) {
      why = "not a move of its own in the disc's tables";
    } else if (m == motion.end() || m->second.small.empty() || m->second.full.empty()) {
      why = "no motion pair on the disc";
    } else {
      const Bytes s = unpack_any(m->second.small), f = unpack_any(m->second.full);
      if (s.size() > kEvenSlot || f.size() > kOddSlot) why = "motion too large for a match";
      else if (!motion_templates(s, &t) || !motion_templates(f, &t2)) why = "motion in another form";
      t.insert(t2.begin(), t2.end());
      for (uint32_t n : t)
        if (why.empty() && (!proof.count(n) || !proof[n].second)) why = "track template " + std::to_string(n) + " not proven";
    }
    if (why.empty()) {
      // (of the hundred's moves in the most places: the nearest, one with the same phases and roles first)
      size_t most = 0;
      for (uint32_t c = id / 100 * 100; c < id / 100 * 100 + 100; ++c)
        if (rows13.count(c) && names13.count(c) && places.count(c)) most = std::max(most, places[c].size());
      const auto want = roles(b[6], id);
      std::pair<int, uint32_t> best{2, ~0u};
      for (uint32_t c = id / 100 * 100; most && c < id / 100 * 100 + 100; ++c) {
        if (!rows13.count(c) || !names13.count(c) || !places.count(c) || places[c].size() != most) continue;
        const std::pair<int, uint32_t> d{roles(a[6], c) == want ? 0 : 1, c > id ? c - id : id - c};
        if (d < best) best = d, base_of[id] = c;
      }
      if (!most) why = "WWE '13 has no move of its hundred";
    }
    if (!why.empty()) ++skipped[why];
    report += std::to_string(id) + " " + (names14.count(id) ? name_of(id) : std::string("-")) +
              (why.empty() ? ": like " + std::to_string(base_of[id]) : ": left out, " + why) + "\n";
  }
  for (auto& [why, n] : skipped) note(std::to_string(n) + " left out: " + why);
  note(std::to_string(base_of.size()) + " moves taken over");
  auto finish = [&] { write_file(out + "/moves_report.txt", Bytes(report.begin(), report.end())); };
  if (base_of.empty()) {
    finish();
    return usable;
  }

  // ---- motions
  std::map<uint32_t, std::vector<uint32_t>> on;  // base -> its new moves
  for (auto& [id, from] : base_of) on[from].push_back(id);
  std::set<uint32_t> placed;
  for (size_t i = 0; i < mots.size(); ++i) {
    const std::string rel = "pac/" + mots[i];
    progress(int(55 + 30 * i / mots.size()), "adding motions to " + mots[i]);
    const Bytes d = w13(rel);
    std::vector<PacGroup> groups;
    bool changed = false;
    for (const auto& e : epk8_entries(d)) {
      if (groups.empty() || groups.back().tag != e.group) groups.push_back({e.group, e.kind, {}});
      Bytes v = sub(d, e.off, e.size);
      if (motion_group(e.group) && magic(v, "PACH")) {
        auto banks = pach_parse(v);
        bool any = false;
        for (auto& [bk, bb] : banks) {
          if (!magic(bb, "PACH")) continue;
          auto xs = pach_parse(bb);
          bool bany = false;
          for (auto& [x, xb] : xs) {
            if (!magic(xb, "PACH")) continue;
            auto ids = pach_parse(xb);
            std::vector<std::pair<uint32_t, Bytes>> add;
            for (auto& [id, r] : ids)
              if (const auto it = on.find(id); it != on.end())
                for (uint32_t n : it->second) add.emplace_back(n, magic(r, "BPE ") ? motion[n].small : motion[n].full), placed.insert(n);
            if (add.empty()) continue;
            ids.insert(ids.end(), add.begin(), add.end());
            std::stable_sort(ids.begin(), ids.end(), [](auto& p, auto& q) { return p.first < q.first; });
            xb = pach_build(ids, pach_align(xb));
            bany = true;
          }
          if (bany) bb = pach_build(xs, pach_align(bb)), any = true;
        }
        if (any) v = pach_build(banks, pach_align(v)), changed = true;
      }
      groups.back().ents.emplace_back(e.name, std::move(v));
    }
    if (!changed) continue;
    write_file(out + "/" + rel, epk8_write(groups));
    pacs->push_back(rel);
  }

  // ---- the move database
  progress(86, "move database");
  g_new_moves = base_of;
  PrmRows mine6;  // (the new moves' sub 6 records only: the disc's others stay out of prm_find_lists)
  for (auto& [key, r] : b[6])
    if (base_of.count(key >> 16)) mine6.emplace(key, r);
  if (!own_lists) prm_find_lists(mine6, a[6], b[4], a[4]);
  b[6] = mine6;
  const PrmRows events13 = a[4];
  for (auto [k, rs] : RS) {
    for (auto& [key, r] : b[k])
      if (base_of.count(key >> 16)) a[k].emplace(key, r);
    prm_store(A, k, a[k]);
  }
  std::map<uint32_t, Bytes> was;
  for (auto& [k, v] : pach_parse(unpack_any(*part_of(top, 0)))) was[k] = v;
  std::vector<std::pair<uint32_t, Bytes>> subs;
  for (auto& [k, v] : was)
    subs.emplace_back(k, unpack_any(v) == A[k] ? v : A[k].empty() ? bpe_store_wrap(Bytes()) : bpe_compress_wrap(A[k]));
  size_t smb_own = 0, smb_base = 0, rti_added = 0;
  for (auto& [pid, pb] : top) {
    if (pid == 0) pb = wrap_like(pb, pach_build(subs, 16));
    if (pid == 5) {  // frame windows of grapples: reversals (a move id), buttons
      const Bytes u = unpack_any(pb), v = part_of(top14, 5) ? unpack_any(*part_of(top14, 5)) : Bytes();
      if (!magic(u, std::string("SMB\0", 4).c_str())) continue;
      Smb s = smb_parse(u);
      const auto have = smb_rows(s);
      std::map<uint32_t, std::vector<Bytes>> disc;
      if (magic(v, std::string("SMB\0", 4).c_str()) && (v.size() - 8) / 20 >= le16(&v[6])) disc = smb_rows(smb_parse(v));
      std::set<std::pair<uint16_t, uint32_t>> known;  // (kind and sub, value) in use in WWE '13
      std::set<uint16_t> kinds;
      for (auto& [id, rs] : have)
        for (auto& r : rs) known.insert({le16(&r[10]), le32(&r[12])}), kinds.insert(le16(&r[10]));
      auto fits = [&](const Bytes& r) {
        const uint32_t val = le32(&r[12]);
        return r[11] == 1 ? kinds.count(le16(&r[10])) && (rows13.count(val) || base_of.count(val)) : known.count({le16(&r[10]), val}) > 0;
      };
      for (auto& [id, from] : base_of) {
        const auto o = disc.find(id);
        if (o != disc.end() && std::all_of(o->second.begin(), o->second.end(), fits)) {
          s.rows.insert(s.rows.end(), o->second.begin(), o->second.end()), ++smb_own;
          continue;
        }
        const auto h = have.find(from);
        if (h == have.end()) continue;
        auto end = [](const PrmRows& t, uint32_t m) {  // the last timed event of a move's first phase
          uint32_t f = 0;
          for (uint32_t role : {0u, 1u})
            if (const auto e = t.find(m << 16 | role); e != t.end())
              for (size_t i = 0; i + 4 <= e->second.ev.size(); i += 4)
                if (const uint32_t x = be16(&e->second.ev[i + 2]); x != 0xffff) f = std::max(f, x);
          return f;
        };
        const double x = end(b[4], id), y = end(events13, from), by = x && y ? x / y : 1.0;
        for (Bytes r : h->second) {
          put_le32(&r[0], (le32(&r[0]) & 0xffff0000u) | id);
          for (size_t at : {size_t(4), size_t(6)}) put_le16(&r[at], uint16_t(std::min(65535.0, std::floor(le16(&r[at]) * by + 0.5))));
          s.rows.push_back(r);
        }
        ++smb_base;
      }
      std::stable_sort(s.rows.begin() + 1, s.rows.end(), [](const Bytes& p, const Bytes& q) { return smb_id(p) < smb_id(q); });
      pb = wrap_like(pb, smb_write(s));
    }
    if (pid == 8 && part_of(top14, 8)) {  // "RTI": u32 count, 32-byte rows (u32 variant << 16 | id), by id
      const Bytes u = unpack_any(pb), v = unpack_any(*part_of(top14, 8));
      const char* tag = "RTI";
      if (u.size() < 8 || v.size() < 8 || std::memcmp(&u[0], tag, 4) || std::memcmp(&v[0], tag, 4)) continue;
      const size_t nu = le32(&u[4]), nv = le32(&v[4]);
      if (8 + 32 * nu > u.size() || 8 + 32 * nv > v.size()) continue;
      std::vector<Bytes> rows;
      for (size_t i = 0; i < nu; ++i) rows.push_back(sub(u, 8 + 32 * i, 32));
      for (size_t i = 0; i < nv; ++i)
        if (base_of.count(le32(&v[8 + 32 * i]) & 0xffff)) rows.push_back(sub(v, 8 + 32 * i, 32)), ++rti_added;
      std::stable_sort(rows.begin(), rows.end(), [](const Bytes& p, const Bytes& q) { return le16(&p[0]) < le16(&q[0]); });
      Bytes o = sub(u, 0, 4);
      app_le32(o, uint32_t(rows.size()));
      for (auto& r : rows) app(o, r);
      pb = wrap_like(pb, o);
    }
  }
  const Bytes prm_new = pach_build(top, 4);
  write_file(out + "/pac/m3.pac", with_entry(m3, "MDAT", "PRM", prm_new));
  pacs->push_back("pac/m3.pac");
  note("move database " + std::to_string(prm.size()) + " -> " + std::to_string(prm_new.size()) + " bytes; windows: " +
       std::to_string(smb_own) + " own, " + std::to_string(smb_base) + " their base's; " + std::to_string(rti_added) + " RTI rows");

  // ---- the move records (the category masks are the lists of Create a Moveset: the disc's only if its lists are the same)
  progress(92, "move records");
  size_t both = 0, equal = 0;
  for (auto& [id, r] : names14)
    if (const auto o = names13.find(id); o != names13.end() && r[24]) ++both, equal += std::equal(r.begin(), r.begin() + 24, o->second.begin());
  const bool own_masks = both && equal * 10 >= both * 9;
  note("move lists: " + std::to_string(equal) + " of " + std::to_string(both) + " moves in the same ones in both games");
  for (auto& [id, from] : base_of) {
    Bytes r = names14.at(id);
    if (!own_masks) std::copy(names13.at(from).begin(), names13.at(from).begin() + 24, r.begin());
    recs.push_back(r);
  }
  write_file(out + "/pac/misc.pac", with_entry(misc, "MOVS", "WAZE", wrap_like(waze, waze_build(unpack_any(waze), recs))));
  pacs->push_back("pac/misc.pac");

  // ---- the editor's preview scripts
  if (const std::string mv = game_path(game, "pac/menu/mvMot.pac"); file_exists(mv)) {
    const Bytes d = load_pac(read_file(mv)), raw = pac_get(d, epk8_entries(d), "MTDA", "WAZA");
    if (!raw.empty()) {
      const Bytes u = unpack_any(raw);
      auto ps = pach_parse(u);
      std::map<uint32_t, Bytes> all(ps.begin(), ps.end());
      size_t n = 0;
      for (auto& [id, from] : base_of)
        if (all.count(from) && !all.count(id))
          if (Bytes s = script_for(all[from], from, id); !s.empty()) all[id] = s, ++n;
      ps.assign(all.begin(), all.end());
      write_file(out + "/pac/menu/mvMot.pac", with_entry(d, "MTDA", "WAZA", wrap_like(raw, pach_build(ps, pach_align(u)))));
      pacs->push_back("pac/menu/mvMot.pac");
      note(std::to_string(n) + " preview scripts");
    }
  }
  std::string txt = "# <new move id> <base move id> (k14port: WWE 2K14 moves)\n";
  for (auto& [id, from] : base_of) {
    txt += std::to_string(id) + " " + std::to_string(from) + "  # " + name_of(id) + "\n";
    if (placed.count(id)) usable.insert(id);
  }
  write_file(out + "/moves.txt", Bytes(txt.begin(), txt.end()));
  finish();
  return usable;
}
