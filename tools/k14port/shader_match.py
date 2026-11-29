#!/usr/bin/env python3
"""WWE '13 port: propose 2K14 shader variants for WWE '13 guest programs 2K14's table does not know.

The adapter reader finds a draw's programs by the XXH3 of the guest microcode (k14rdr fx_registry.h kHashes). WWE '13's wrestler and crowd
programs are different bytes, so their draws are "missing a shader". With --wwe13_k14_shader_dump_dir=<dir> the reader writes every guest
program it meets as <hash>.vs / <hash>.ps (game data: local only, never commit). This script decodes each one's signature (float constants
read, vertex fetch count, texture fetch slots) and compares it with each 2K14 variant's (its constant ranges, attributes and samplers in
fx_registry.h, which were made from 2K14's microcode).

  python3 shader_match.py <dump dir> [--registry fx_registry.h] [--out shader_alias.tsv]

Output: a check line (the dumps 2K14's table already knows, matched as if unknown: how often the best guess is the variant kHashes names;
trust the proposals only as far as this goes), then shader_alias.tsv: one row per unknown program, "<hash>\t<variant>\t<score>\t<runner-up>".
Rows below --min score, or too close to the runner-up, are written commented out ('#'). Feed the file to the game with
--wwe13_k14_shader_alias=<path on the device>.

The hashes are not computed here (the reader names each file by its hash).
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REGISTRY = os.path.join(HERE, "..", "..", "game", "k14rdr", "src", "renderer", "shaders", "spv", "fx_registry.h")


# ---- fx_registry.h ---------------------------------------------------------------------------------------------------------------

def parse_registry(path):
    text = open(path, encoding="utf-8").read()
    arrays = {}
    for m in re.finditer(r"inline constexpr (ConstantRange|Attribute|Sampler) (k[CAS]_\w+)\[\] = \{(.*?)\};", text):
        rows = [tuple(int(x) for x in r.split(",")) for r in re.findall(r"\{([^{}]*)\}", m.group(3))]
        arrays[m.group(2)] = rows
    vbody = re.search(r"inline constexpr Variant kVariants\[\] = \{(.*?)\n\};", text, re.S).group(1)
    variants = []
    for row in re.findall(r"^\s*\{(.*)\},?\s*$", vbody, re.M):
        f = [x.strip() for x in row.split(",")]
        name = f[0].strip('"')
        consts = arrays.get(f[5], []) if f[5] != "nullptr" else []
        attrs = arrays.get(f[9], []) if f[9] != "nullptr" else []
        samplers = arrays.get(f[11], []) if f[11] != "nullptr" else []
        regs, arrays_ = set(), []
        for reg, count, _off, _blend in consts:
            regs.update(range(reg, reg + count) if count <= 4 else [reg])  # a long range is an indexed array: the microcode names its base
            if count > 4:
                arrays_.append((reg, count))  # ... or an element of it (an offset read): score() folds those onto the base
        variants.append({
            "name": name,
            "pixel": name.endswith("_fragment"),
            "consts": regs,
            "arrays": arrays_,
            "attrs": len(attrs),
            "samplers": frozenset(s[0] for s in samplers),
        })
    hashes = {}
    hbody = re.search(r"inline constexpr HashEntry kHashes\[\] = \{(.*?)\n\};", text, re.S).group(1)
    for h, v in re.findall(r"\{0x([0-9A-Fa-f]+)ull, (\d+)\}", hbody):
        hashes[int(h, 16)] = int(v)
    return variants, hashes


# ---- Xenos microcode (big-endian dwords, as the reader dumps it) ----------------------------------------------------------------

VEC_ARGS = {8: 1, 9: 1, 10: 1, 19: 1, 29: 1, 11: 3, 12: 3, 13: 3, 14: 3, 17: 3}  # the rest take 2
VEC_NO_DEST_OK = set(range(20, 28)) | {29}   # predicate set / kill / mova: used without a write mask
SCALAR_RETAIN_PREV = 50
SCALAR_NO_DEST_OK = set(range(23, 25)) | set(range(27, 40))
SCALAR_CONST_OPS = set(range(42, 48))       # mul/add/sub_const_0/1: src3 is a constant


def be32(b, i):
    return int.from_bytes(b[4 * i:4 * i + 4], "big")


def signature(code, pixel):
    dwords = len(code) // 4
    consts, tslots = set(), set()
    vfetch = 0
    bound = dwords // 3
    pair = 0
    while pair < bound:
        w0, w1, w2 = be32(code, 3 * pair), be32(code, 3 * pair + 1), be32(code, 3 * pair + 2)
        for c in (w0 | ((w1 & 0xFFFF) << 32), (w1 >> 16) | (w2 << 16)):
            opcode = (c >> 44) & 0xF
            if not (1 <= opcode <= 6 or opcode in (13, 14)):
                continue
            address, count, sequence = c & 0xFFF, (c >> 12) & 7, (c >> 16) & 0xFFF
            if not count:
                continue
            bound = min(bound, address)
            for k in range(count):
                at = (address + k) * 3
                if at + 3 > dwords:
                    continue
                f0, f1, f2 = be32(code, at), be32(code, at + 1), be32(code, at + 2)
                if (sequence >> (2 * k)) & 1:  # fetch
                    op = f0 & 0x1F
                    if op == 0 and not pixel:
                        vfetch += 1
                    elif op == 1:
                        tslots.add((f0 >> 20) & 0x1F)
                    continue
                # ALU: which sources the vector and scalar halves read, and which of them are constants (sel bit 0)
                vec_op = (f2 >> 24) & 0x1F
                sca_op = (f0 >> 26) & 0x3F
                vmask, smask = (f0 >> 16) & 0xF, (f0 >> 20) & 0xF
                used = set()
                if vmask or vec_op in VEC_NO_DEST_OK:
                    used.update(range(1, VEC_ARGS.get(vec_op, 2) + 1))
                if sca_op != SCALAR_RETAIN_PREV and (smask or sca_op in SCALAR_NO_DEST_OK):
                    used.add(3)
                regs = {1: (f2 >> 16) & 0xFF, 2: (f2 >> 8) & 0xFF, 3: f2 & 0xFF}
                sels = {1: (f2 >> 31) & 1, 2: (f2 >> 30) & 1, 3: (f2 >> 29) & 1}
                for s in used:
                    if not sels[s] or (s == 3 and sca_op in SCALAR_CONST_OPS):
                        consts.add(regs[s])
        pair += 1
    return {"consts": consts, "attrs": vfetch, "samplers": frozenset(tslots)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def fold(regs, var, noise):
    """The decoded registers as the registry would name them: noise dropped, an element of an indexed array named by its base."""
    out = set()
    for r in regs:
        if r in noise:
            continue
        out.add(next((base for base, count in var["arrays"] if base <= r < base + count), r))
    return out


def score(sig, var, noise=frozenset()):
    jac = jaccard(fold(sig["consts"], var, noise), var["consts"])
    samp = jaccard(sig["samplers"], var["samplers"])
    if var["pixel"]:
        return 0.7 * jac + 0.3 * samp
    return 0.7 * jac + 0.15 * (sig["attrs"] == var["attrs"]) + 0.15 * samp


def learn_noise(known, variants):
    """Registers the decoder reports in known programs (same bytes as 2K14's) that no variant of that stage lists: literal or
    sentinel constants (c252-c255 mostly), not inputs. Learned per stage from the dumps whose variant kHashes names."""
    noise = {}
    for pixel in (False, True):
        listed = set().union(*(v["consts"] for v in variants if v["pixel"] == pixel))
        seen = [sig["consts"] - variants[vi]["consts"] for p, sig, vi in known if p == pixel]
        counts = {}
        for extra in seen:
            for r in extra:
                counts[r] = counts.get(r, 0) + 1
        noise[pixel] = frozenset(r for r, c in counts.items() if r not in listed and c * 10 >= len(seen))
    return noise


def ranked(sig, pixel, variants, noise=frozenset()):
    rows = [(score(sig, v, noise), i) for i, v in enumerate(variants) if v["pixel"] == pixel]
    rows.sort(key=lambda r: (-r[0], variants[r[1]]["name"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps")
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--out", default="shader_alias.tsv")
    ap.add_argument("--min", type=float, default=0.9, help="lowest score written uncommented (default 0.9)")
    ap.add_argument("--gap", type=float, default=0.02, help="least lead over the runner-up with another name (default 0.02)")
    args = ap.parse_args()

    variants, hashes = parse_registry(args.registry)
    dumps = []
    for fn in sorted(os.listdir(args.dumps)):
        m = re.fullmatch(r"([0-9A-Fa-f]{16})\.(vs|ps)", fn)
        if not m:
            continue
        h, pixel = int(m.group(1), 16), m.group(2) == "ps"
        dumps.append((h, pixel, signature(open(os.path.join(args.dumps, fn), "rb").read(), pixel)))
    # Registers no variant lists can't favour one variant over another, so learning them from the known dumps keeps the check fair.
    noise = learn_noise([(p, s, hashes[h]) for h, p, s in dumps if h in hashes], variants)
    for pixel in (False, True):
        print(f"ignored as {'PS' if pixel else 'VS'} literals: {sorted(noise[pixel]) or 'none'}")
    known_ok = known_n = 0
    unknown = []
    for h, pixel, sig in dumps:
        rk = ranked(sig, pixel, variants, noise[pixel])
        if h in hashes:
            known_n += 1
            want = variants[hashes[h]]["name"]
            best = rk[0][0] if rk else 0
            # a tie at the top counts as right if the wanted name is among the tied
            known_ok += any(variants[i]["name"] == want for s, i in rk if s == best)
        else:
            unknown.append((h, pixel, sig, rk))

    if known_n:
        print(f"check: {known_ok} of {known_n} known programs get their own variant as the best guess ({100.0 * known_ok / known_n:.0f}%)")
    else:
        print("check: no known programs among the dumps (nothing to check the guesses against)")

    written = commented = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        out.write("# WWE '13 port: proposed aliases (tools/k14port/shader_match.py). hash, 2K14 variant, score, runner-up\n")
        for h, pixel, sig, rk in unknown:
            if not rk:
                continue
            s0, i0 = rk[0]
            runner = next(((s, i) for s, i in rk[1:] if variants[i]["name"] != variants[i0]["name"]), (0.0, i0))
            ok = s0 >= args.min and s0 - runner[0] >= args.gap
            line = f"{h:016X}\t{variants[i0]['name']}\t{s0:.3f}\t{variants[runner[1]]['name']} {runner[0]:.3f}\n"
            out.write(line if ok else "#" + line)
            written += ok
            commented += not ok
    print(f"{len(unknown)} unknown programs: {written} aliases written, {commented} left commented out -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
