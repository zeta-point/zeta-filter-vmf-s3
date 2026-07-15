# cbench — C implementations for computational-cost validation

C ports of the four attitude filters compared in the article (Zeta, Mahony,
Madgwick, MEKF), used to back the per-cycle computational-cost claims with
measured numbers:

- **host build (gcc/Linux)** — verifies that the C filters reproduce the
  Python reference implementation step by step, and provides host timing;
- **STM32 build (arm-none-eabi)** — bare-metal firmware for the
  **STM32F429I-DISCO** (Cortex-M4F @ 180 MHz) that measures DWT `CYCCNT`
  cycles per predict+update cycle for each filter.

The C code is proof-of-operations tooling; it is not part of the article.

## Workflow

```
make reference   # export reference.csv from ../..../simulation/run.py (seed 42)
make verify      # gcc double+float builds, per-step comparison vs Python
make bench       # host ns/cycle timing
make m4          # build/cbench_m4.elf + .bin for the F429I-DISCO
```

Flash `build/cbench_m4.bin` at `0x08000000` (`make flash-m4`, or `st-flash
write ...` / STM32CubeProgrammer). Results are printed on **USART3, PB10,
8N1** for an attached HC-05 bluetooth module (`tools/receive_hc05.py` reads
them over RFCOMM); the baud must match the module — factory modules run at
9600 (the default), reconfigured ones need e.g. `make m4 BAUD=115200`. Note
that `st-flash --reset` may leave the core halted under debug; if no output
appears, release it with a power-cycle, the board's reset button, or
`st-util` + gdb `monitor reset`.

## Verification contract

`tools/export_reference.py` runs the canonical Python simulation
(`simulation/run.py`) for 30 s at 100 Hz (seed 42, anisotropic noise
σ_a=0.002, σ_m=0.03, σ_g²=1e-4) with fixed round parameters (Zeta residual
scale 1.0, Mahony k_p=8, Madgwick β=0.13, MEKF R-scale 1.0) and dumps the
sensor stream plus per-step filter states to `reference.csv`. The host
`verify` binaries replay the stream through the C filters and compare per
step:

- QUEST quaternion, Fisher κ_obs, Zeta state ζ and κ, Mahony/MEKF quaternions
  — tight tolerances (double build ~1e-9 on 1−|⟨q_C,q_py⟩|);
- Madgwick — the Python reference uses a finite-difference gradient, ported
  here verbatim in double precision (`madgwick_fd_*`) and verified tightly.
  The analytical-Jacobian MARG algorithm (Madgwick 2011) is present in two
  mathematically identical forms, verified against each other per step to
  machine precision: `madgwick.c` (the authors' original hand-optimized
  code) and `madgwick_plain.c` (the same algorithm in the plain helper-based
  style of the other filters). The article's tables report the plain form
  (style-matched comparison); the original is measured alongside to quantify
  the implementation-style effect.

The float build shows the precision cost of running on the M4's
single-precision FPU (tolerances relaxed accordingly).

## Measurement levels

Three complementary metrics, strictest available at each level:

1. `make ops` — **exact dynamic operation counts**: sources recompiled with an
   operator-counting arithmetic type (`-DZF_COUNT_OPS`, C++); every executed
   add/sub, mul, div, sqrt, trig call is counted over the reference stream.
   Same convention as Madgwick's published 277-op figure (FMA not folded).
2. `tools/count_asm.py` — **static FP instruction mix** from the M4
   disassembly with call-graph rollup: shows MAC fusion and the div/sqrt
   share. Not a dynamic count (branches overcounted, loops counted once —
   the MEKF's 6×6 loops make its static number meaningless; use level 1/3).
3. On-target **DWT CYCCNT cycles** (`make m4`) — exact silicon cost.
   Cortex-M4 is in-order/single-issue with fixed FPU timings (add/mul/FMA
   ≈ 1 cycle throughput, VDIV.F32 = VSQRT.F32 = 14), so cycle counts are
   deterministic; the firmware prints min/avg/max to demonstrate it. Note
   that no available emulator (QEMU, Fast Models, Keil sim) is
   cycle-accurate for the M4 — real silicon + DWT *is* the rigorous method.

Builds use `-std=c99`, which implies `-ffp-contract=off` (no automatic
mul+add fusion). This is deliberate: fusion changes rounding and would break
the bit-level verification against Python. A production build with
`-ffp-contract=fast` would be slightly faster on the M4 FPU at the cost of
bit-exactness.

## Notes

- QUEST is solved by the classical characteristic-equation + Newton–Raphson
  route (as costed in the article), not the eigendecomposition used by
  NumPy — agreement is at solver precision. The 180°-singular QUEST case
  (γ → 0, method of sequential rotations) is not implemented; it does not
  occur on the benchmark stream.
- κ_obs = 4·λ_min(F) is computed by the two-vector closed form of the
  smallest eigenvalue (~15 flops), matching Section 5.3 of the article.
- MEKF uses Gauss–Jordan with partial pivoting for the 6×6 innovation
  inverse and the Joseph-form covariance update, exactly as the Python code.
