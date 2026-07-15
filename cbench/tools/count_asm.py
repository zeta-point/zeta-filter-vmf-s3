#!/usr/bin/env python3
"""Static FP-instruction mix of the M4 build, per filter, from disassembly.

Counts VFP instructions (vadd/vsub/vmul/vfma-family/vdiv/vsqrt/vneg/vabs/
vcmp) in each function of build/cbench_m4.elf and rolls up the call graph
(each `bl callee` adds the callee's counts once — exact for straight-line
code, which all filters except the MEKF's 6x6 loops are).

Caveats printed with the results:
  - loops are NOT weighted (fixed-bound 6x6 loops in the MEKF, the Newton
    iterations in QUEST): static counts under-represent them;
  - branches counted as always-taken paths (upper bound for guard branches).
Use `make ops` for exact dynamic operation counts and the on-target DWT run
for exact cycles; this table's purpose is the instruction mix — in
particular how many source mul+add pairs the compiler fused into single
vfma/vmls MAC instructions.

Usage: python3 tools/count_asm.py [build/cbench_m4.elf]
"""
import re
import subprocess
import sys
import os

ELF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "build", "cbench_m4.elf")

OBJDUMP = "arm-none-eabi-objdump"

CATS = [
    ("mac", re.compile(r"\bv(fma|fms|fnma|fnms|mla|mls|nmla|nmls)\.f32")),
    ("add", re.compile(r"\bv(add|sub|neg|abs)\.f32")),
    ("mul", re.compile(r"\bvmul\.f32")),
    ("div", re.compile(r"\bvdiv\.f32")),
    ("sqrt", re.compile(r"\bvsqrt\.f32")),
    ("cmp", re.compile(r"\bvcmpe?\.f32")),
]
BL = re.compile(r"\bbl\s+[0-9a-f]+\s+<([A-Za-z_][A-Za-z0-9_]*)>")

out = subprocess.run([OBJDUMP, "-d", ELF], capture_output=True, text=True,
                     check=True).stdout

funcs = {}   # name -> {cat: n, calls: [callee...]}
cur = None
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([A-Za-z_][A-Za-z0-9_.]*)>:$", line)
    if m:
        cur = m.group(1)
        funcs[cur] = {c: 0 for c, _ in CATS}
        funcs[cur]["calls"] = []
        continue
    if cur is None:
        continue
    for cat, rx in CATS:
        if rx.search(line):
            funcs[cur][cat] += 1
            break
    mb = BL.search(line)
    if mb:
        funcs[cur]["calls"].append(mb.group(1))


def rollup(name, seen=None):
    """Counts of function + its callees (each call site counted once)."""
    if seen is None:
        seen = set()
    if name not in funcs or name in seen:
        return {c: 0 for c, _ in CATS}
    seen = seen | {name}
    tot = {c: funcs[name][c] for c, _ in CATS}
    for callee in funcs[name]["calls"]:
        sub = rollup(callee, seen)
        for c, _ in CATS:
            tot[c] += sub[c]
    return tot


GROUPS = {
    "mahony (update)": ["mahony_update"],
    "zeta (predict+quest+kobs+update)": ["zeta_predict", "quest_solve",
                                         "kappa_obs_fisher", "zeta_update"],
    "madgwick (update)": ["madgwick_update"],
    "mekf (predict+update) [LOOPS!]": ["mekf_predict", "mekf_update_joint"],
}

hdr = ["mac", "add", "mul", "div", "sqrt", "cmp"]
print(f"static FP instruction mix (M4 build, -O2){'':>18s}")
print(f"{'group':34s} " + " ".join(f"{h:>5s}" for h in hdr) +
      "   FLOPs(mac=2)")
for label, fns in GROUPS.items():
    tot = {c: 0 for c, _ in CATS}
    for fn in fns:
        r = rollup(fn)
        for c, _ in CATS:
            tot[c] += r[c]
    flops = 2*tot["mac"] + tot["add"] + tot["mul"] + tot["div"] + tot["sqrt"]
    print(f"{label:34s} " + " ".join(f"{tot[h]:5d}" for h in hdr) +
          f"   {flops:5d}")

print("\nnotes: loop bodies counted ONCE (MEKF 6x6 loops and QUEST Newton")
print("iterations are under-represented); this is the instruction MIX, not")
print("a dynamic count — see `make ops` (exact ops) and the DWT run (cycles).")
