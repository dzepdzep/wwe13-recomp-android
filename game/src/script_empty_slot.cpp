// WWE '13: match scripts (Lua) asking about a wrestler slot that is empty. Hand-written; not generated.
//
// sub_826FD998(lua state, argument) gives the wrestler of the slot (0-8, table 0x83408DC0) a script names, or 0 when
// nobody is there. 54 of the game's 255 script functions test for 0 and answer 0 / false (a setter does nothing); the
// ones below read through the 0. A 30-man Royal Rumble crashed that way in GetSex (sub_826D3228, read of 0x00000AE8,
// Flip 2, 2026-12-25). They get the same answer here. With a wrestler in the slot nothing changes. Functions that hand
// the pointer on to code that tests it, or where that is not clear, are not in the list.
// WWE13_SCRIPT_SLOT_CHECK=0: off.
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

#include <rex/logging.h>
#include <rex/ppc/context.h>
#include "rex_compat.h"

extern "C" PPC_FUNC(sub_826FD998);  // the slot's wrestler
extern "C" PPC_FUNC(sub_82B2E468);  // lua_settop
extern "C" PPC_FUNC(sub_82B2F390);  // lua_pushboolean
extern "C" PPC_FUNC(sub_82B2F028);  // lua_pushinteger
extern "C" PPC_FUNC(sub_82B2EFB0);  // lua_pushnumber

namespace {
enum Answer { kNone, kBool, kInt, kNum, kPos };  // (results: none, false, 0, 0.0, three 0.0)

// Who is in the match and what they do, every 10 s (mods on, or WWE13_SLOT_LOG=1), read on the thread the scripts run
// on: a 30-man Rumble stood still after a mod wrestler was loaded (2026-12-25), and moves were reported to freeze.
// Fields as the script functions read them: act number and variant (+28 ->), frame (+224) of length (+40), position
// (+96), place (+160), out (+501), target (+2400, its slot at +1156), the superstar's object (+2792).
void LogSlots(uint8_t* base) {
  static const bool on = [] {
    const char* e = std::getenv("WWE13_SLOT_LOG");
    if (e && *e) return *e != '0';
    const char* m = std::getenv("REX_MOD_OVERLAYS");
    return m && *m;
  }();
  if (!on) return;
  // the last acts of each wrestler (which move came before a freeze)
  struct Past { uint32_t act[8]; uint32_t n; };
  static Past past[9] = {};
  for (uint32_t i = 0; i < 9; ++i) {
    const uint32_t w = PPC_LOAD_U32(0x83408DC0u + i * 4), a = w ? PPC_LOAD_U32(w + 28) : 0;
    if (!a) continue;
    const uint32_t act = PPC_LOAD_U32(a);
    if (past[i].n == 0 || past[i].act[(past[i].n - 1) % 8] != act) past[i].act[past[i].n++ % 8] = act;
  }
  static std::atomic<int64_t> next{0};
  const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
  int64_t due = next.load();
  if (now < due || !next.compare_exchange_strong(due, now + 10)) return;
  static int lines = 0;
  if (lines++ >= 720) return;  // (two hours)
  struct Was { uint32_t who, act; float x, z; int64_t since, act_since; };
  static Was was[9] = {};
  std::string s;
  for (uint32_t i = 0; i < 9; ++i) {
    const uint32_t w = PPC_LOAD_U32(0x83408DC0u + i * 4);
    if (!w) { was[i].who = 0; continue; }
    const auto num = [&](uint32_t off) { return std::bit_cast<float>(uint32_t(PPC_LOAD_U32(w + off))); };
    const uint32_t a = PPC_LOAD_U32(w + 28), profile = PPC_LOAD_U32(w + 2792), target = PPC_LOAD_U32(w + 2400);
    const uint32_t act = a ? PPC_LOAD_U32(a) : 0;
    const int id = profile ? int(PPC_LOAD_U16(profile + 36 + 0x34)) : -1;  // (the object's copy of the record: its id)
    const float x = num(96), z = num(104);
    Was& p = was[i];
    if (p.who != w || p.act != act) p.act_since = now;
    if (p.who != w || p.act != act || std::fabs(p.x - x) > 1.0f || std::fabs(p.z - z) > 1.0f) p = {w, act, x, z, now, p.act_since};
    s += fmt::format(" | {}: superstar {} act {}/{} frame {:.0f}/{} at {:.0f},{:.0f},{:.0f} place {}{} target {} still {} s, same act {} s", i, id,
                     act >> 16, act & 0xFFFF, num(224), PPC_LOAD_U32(w + 40), x, num(100), z, PPC_LOAD_U8(w + 160),
                     PPC_LOAD_U8(w + 501) ? " OUT" : "", target ? int(PPC_LOAD_U32(target + 1156)) : -1, now - p.since,
                     now - p.act_since);
    s += ", acts before:";
    for (uint32_t k = past[i].n > 8 ? past[i].n - 8 : 0; k < past[i].n; ++k)
      s += fmt::format(" {}/{}", past[i].act[k % 8] >> 16, past[i].act[k % 8] & 0xFFFF);
  }
  if (!s.empty()) REXLOG_INFO("[wwe13-slots]{}", s);
}

// true: the slot is empty and the script has its answer
bool AnswerEmptySlot(PPCContext& ctx, uint8_t* base, uint32_t argument, Answer answer, uint32_t fn, const char* name) {
  static const bool on = [] { const char* e = std::getenv("WWE13_SCRIPT_SLOT_CHECK"); return !e || *e != '0'; }();
  LogSlots(base);
  if (!on) return false;
  const uint32_t lua = ctx.r3.u32;
  PPCContext c = ctx;
  c.r4.u64 = argument;
  sub_826FD998(c, base);
  if (c.r3.u32 != 0) return false;
  static std::atomic<int> logged{0};
  if (logged++ < 40) REXLOG_WARN("[wwe13-script] {} (sub_{:08X}) asked about an empty wrestler slot", name, fn);
  if (answer != kNone) {
    c = ctx;
    c.r3.u64 = lua, c.r4.u64 = 0;
    sub_82B2E468(c, base);
    for (int i = 0; i < (answer == kPos ? 3 : 1); ++i) {
      c = ctx;
      c.r3.u64 = lua, c.r4.u64 = 0;
      c.f1.f64 = 0.0;
      if (answer == kBool) sub_82B2F390(c, base);
      else if (answer == kInt) sub_82B2F028(c, base);
      else sub_82B2EFB0(c, base);
    }
  }
  ctx.r3.u64 = answer == kNone ? 0 : answer == kPos ? 3 : 1;
  return true;
}
}  // namespace

// X(function, argument that names the slot, answer, script name)
#define SCRIPT_FUNCTIONS(X) \
  X(826D0270, 1, kNone, "SetShock") \
  X(826D02D8, 1, kNone, "SetVerticalGroggy") \
  X(826D0340, 1, kNum, "GetDead") \
  X(826D03B8, 1, kInt, "GetTeam") \
  X(826D0420, 1, kNum, "GetKenri") \
  X(826D0498, 1, kInt, "GetWeaponNo") \
  X(826D0500, 1, kNone, "SetWeaponNo") \
  X(826D0568, 1, kBool, "IsWaitingGrappleBlow") \
  X(826D05D8, 1, kInt, "GetHaveWeaponModelNo") \
  X(826D0820, 1, kBool, "IsLookOut") \
  X(826D08D0, 1, kNone, "ClearAite") \
  X(826D0970, 1, kInt, "GetDir") \
  X(826D09D8, 1, kInt, "GetDirCam") \
  X(826D0A40, 1, kNone, "SetRope") \
  X(826D0AA8, 1, kNone, "SetNearRope") \
  X(826D0B10, 1, kNone, "SetNearRopeDir") \
  X(826D0B78, 1, kInt, "GetRope") \
  X(826D0BE0, 1, kInt, "GetRopeOffset") \
  X(826D0C60, 1, kNone, "SetCorner") \
  X(826D0CC8, 1, kInt, "GetCorner") \
  X(826D0DB8, 1, kInt, "IsDownFaceUp") \
  X(826D0E20, 1, kBool, "IsRopeStopHaveWp") \
  X(826D0EA0, 1, kBool, "IsRingStopHaveWp") \
  X(826D0F20, 1, kPos, "GetPos") \
  X(826D0F98, 1, kNum, "GetPosY") \
  X(826D0FF8, 1, kPos, "GetRot") \
  X(826D1070, 1, kNum, "GetRotY") \
  X(826D13F0, 1, kInt, "GetTargetIndex") \
  X(826D1460, 1, kNone, "SetTargetIndex") \
  X(826D16F0, 1, kInt, "GetOpponentIndex") \
  X(826D17D0, 1, kNone, "SetDashWaitCount") \
  X(826D1838, 1, kNone, "SetApronMoves") \
  X(826D18A0, 1, kNone, "SetStrikeOn") \
  X(826D1A78, 1, kInt, "GetTotalFrame") \
  X(826D1B58, 1, kNone, "SetPreBtnDash") \
  X(826D1BC0, 1, kNum, "GetDashThrow") \
  X(826D1C38, 1, kNum, "GetForceNaviIsPeoples") \
  X(826D1D18, 1, kNone, "SetGrappleButton") \
  X(826D1D98, 1, kNone, "SetCageUpReversal") \
  X(826D1E00, 1, kNone, "SetGrappleStrikeReversal") \
  X(826D1F30, 1, kNone, "ResetActDrop") \
  X(826D2488, 1, kNum, "GetShock") \
  X(826D24F0, 1, kInt, "GetWeightType") \
  X(826D2A40, 1, kInt, "GetPlace") \
  X(826D2AA0, 1, kNone, "SetPos") \
  X(826D2B40, 1, kPos, "GetPosWp") \
  X(826D2BF0, 1, kNone, "AddMomentum") \
  X(826D2EA0, 1, kInt, "GetFrame") \
  X(826D31A0, 1, kNum, "GetToughnessRate") \
  X(826D3228, 1, kInt, "GetSex") \
  X(826D3408, 1, kBool, "IsCompState") \
  X(826D3500, 1, kInt, "GetNearAnnTableIndex") \
  X(826D4890, 1, kNone, "") \
  X(826D4908, 1, kNone, "") \
  X(826D4970, 1, kNone, "") \
  X(826D49D0, 1, kNone, "") \
  X(826D4A20, 1, kNone, "") \
  X(826D4B70, 1, kNone, "") \
  X(826D4BD8, 1, kNone, "") \
  X(826D4C40, 1, kNone, "") \
  X(826D4CA8, 1, kNone, "") \
  X(826D4D28, 1, kNone, "") \
  X(826D4DA8, 1, kBool, "") \
  X(826D5AA8, 1, kBool, "") \
  X(826D5B68, 1, kBool, "") \
  X(826D5C28, 1, kBool, "") \
  X(826D7038, 1, kBool, "") \
  X(826D7158, 1, kBool, "") \
  X(826D75E8, 1, kNone, "CheckLadderWaitTarget") \
  X(826D7670, 1, kNone, "") \
  X(826D7730, 1, kNone, "") \
  X(826D77E8, 1, kInt, "") \
  X(826D82B0, 1, kNone, "") \
  X(826D8608, 1, kNone, "") \
  X(826D8698, 1, kNone, "") \
  X(826D8720, 1, kNone, "") \
  X(826D8778, 1, kNone, "") \
  X(826D8950, 1, kInt, "") \
  X(826D89F0, 1, kInt, "") \
  X(826D8A90, 1, kNone, "") \
  X(826D8DB8, 1, kBool, "IsSubmissionStartTapOut") \
  X(826D8E20, 1, kBool, "IsSubmissionStartRelease") \
  X(826D8E88, 1, kNone, "SetSubmissionMotionNextSub") \
  X(826D8F58, 1, kInt, "GetSubmissionNextSub") \
  X(826D9150, 1, kNone, "") \
  X(826DB3C0, 1, kInt, "") \
  X(826DB4F8, 1, kNone, "") \
  X(826DB798, 1, kNone, "") \
  X(826DB840, 1, kNone, "") \
  X(826DBA68, 1, kNone, "") \
  X(826DBAE8, 1, kNone, "") \
  X(826DBBD0, 1, kNone, "") \
  X(826DBEF8, 1, kInt, "") \
  X(826DE7C8, 1, kNone, "") \
  X(826DE898, 1, kNone, "") \
  X(826DE968, 1, kNone, "") \
  X(826DF888, 1, kInt, "") \
  X(826E04B8, 1, kBool, "") \
  X(826E0568, 1, kBool, "") \
  X(826E0648, 1, kNone, "") \
  X(826E06D0, 1, kNone, "") \
  X(826E0758, 1, kNone, "") \
  X(826E07E0, 1, kNone, "") \
  X(826E14F8, 1, kBool, "") \
  X(826E15C8, 1, kBool, "") \
  X(826E1630, 1, kBool, "") \
  X(826E16E0, 1, kBool, "") \
  X(826E1760, 1, kBool, "") \
  X(826E19D0, 1, kNone, "") \
  X(826E1C30, 1, kNone, "") \
  X(826E1D30, 1, kNone, "") \
  X(826E1E80, 1, kNone, "") \
  X(826E1F18, 1, kNone, "") \
  X(826E2030, 1, kNone, "") \
  X(826E2098, 1, kNone, "") \
  X(826E22D0, 1, kNone, "") \
  X(826E23B8, 1, kInt, "") \
  X(826E2550, 1, kBool, "IsDashStrikeEnable") \
  X(826E25D0, 1, kBool, "IsTargetRumbleDownMotion") \
  X(826E2648, 1, kBool, "IsTargetGimmickGrappleGroggyMotion") \
  X(826E26C0, 1, kBool, "IsTargetApronMotion") \
  X(826E2768, 1, kBool, "IsTargetCornerInvertGroggyMotion") \
  X(826E27E8, 1, kBool, "IsTargetCornerFrontGroggyMotion") \
  X(826E2860, 1, kBool, "IsTargetCornerBackGroggyMotion") \
  X(826E28D8, 1, kBool, "IsTargetCornerUnderGroggyMotion") \
  X(826E2958, 1, kBool, "IsTargetCornerDoubleGroggyMotion") \
  X(826E29D8, 1, kBool, "IsMotionRopeActOk") \
  X(826E2A48, 1, kBool, "IsMotionAllDiveDageki") \
  X(826E2AB8, 1, kBool, "IsPlaceRingDetails") \
  X(826E2B48, 1, kBool, "IsPlaceRingDetails2") \
  X(826E2BC8, 1, kBool, "CheckCornerSpringboardAttack") \
  X(826E2C60, 1, kBool, "CheckCornerUse") \
  X(826E2CD0, 1, kNum, "GetTargetKyoriCalc") \
  X(826E2D40, 1, kBool, "CheckIsOkDashSpringboardAttackDirection") \
  X(826E2F00, 1, kNone, "ResetActRope") \
  X(826E2F40, 1, kBool, "") \
  X(826E3118, 1, kBool, "") \
  X(826E3190, 1, kBool, "") \
  X(826E3318, 1, kBool, "IsTargetCornerTopGroggyMotion") \
  X(826E33B0, 1, kBool, "IsTargetCornerWpGroggyMotion") \
  X(826E3440, 1, kBool, "IsDagekiCountLimitToOverDashCount") \
  X(826E34E8, 1, kNone, "") \
  X(826E3590, 1, kBool, "") \
  X(826E3630, 1, kBool, "") \
  X(826E36D8, 1, kNum, "") \
  X(826E3770, 1, kBool, "") \
  X(826E3810, 1, kBool, "") \
  X(826E3920, 1, kInt, "") \
  X(826E3A80, 1, kInt, "") \
  X(826E3C08, 1, kInt, "") \
  X(826E3D60, 1, kInt, "") \
  X(826E3F28, 1, kInt, "") \
  X(826E4278, 1, kBool, "IsTargetWeaponTable") \
  X(826E4320, 1, kBool, "IsTargetWeaponLadder") \
  X(826E43D0, 1, kBool, "CheckTargetDirection") \
  X(826E4570, 1, kBool, "") \
  X(826E4710, 1, kBool, "") \
  X(826E47F8, 1, kInt, "") \
  X(826E9758, 1, kNone, "SetPinFallTarget") \
  X(826E9820, 1, kNone, "TargetFromSliding")

#define X(addr, argument, answer, name)                                                    \
  extern "C" PPC_FUNC(__imp__sub_##addr);                                                  \
  extern "C" PPC_FUNC(sub_##addr) {                                                        \
    if (!AnswerEmptySlot(ctx, base, argument, answer, 0x##addr##u, name)) __imp__sub_##addr(ctx, base); \
  }
SCRIPT_FUNCTIONS(X)
#undef X
