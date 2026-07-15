# zeta-filter-vmf-s3

Reference implementation and numerical experiments for the **Zeta filter** — an
attitude estimator whose state is the natural parameter ζ = κμ ∈ ℝ⁴ of the von
Mises–Fisher (vMF) distribution on the unit-quaternion sphere S³.

This repository contains the code behind the paper's validation. The filter is
compared against the Mahony complementary filter, the Madgwick gradient-descent
filter, and the multiplicative extended Kalman filter (MEKF) across three tiers:

- **Synthetic simulation** — anisotropic and isotropic observation noise, with
  bias and noise sweeps, convergence from wrong initial conditions, and a
  settled 180° world-frame flip.
- **Recorded flights** — a flying-wing UAV log and an EFIS-referenced light
  aircraft flight. These use third-party data that is **not** redistributed
  here; see [Flight-data availability](#flight-data-availability).
- **On-target cost** — measured scalar-operation and STM32F429 (Cortex-M4F)
  cycle counts for all four filters, in [`cbench/`](cbench/README.md).

## Repository contents

| File | Role |
|---|---|
| `run.py` | Full simulation harness — sensor model, four filter implementations (Zeta, Mahony, Madgwick, MEKF), tuning sweep, and result caching. |
| `plot_bessel_split.py` | Bessel-ratio validation panels (`fig_bessel_ratio.*`, `fig_bessel_error.*`). |
| `plot_comparison_split.py` | Anisotropic tracking-error / concentration / true-ω panels (`fig_comparison_error.*`, `fig_comparison_kappa.*`, `fig_comparison_omega.*`). |
| `plot_convergence_split.py` | 180° wrong-initialisation convergence (`fig_convergence_3x1.*`). |
| `plot_noise_split.py` | Anisotropic RMSE vs. gyroscope noise sweep (`fig_noise_sweep_3x2.*`). |
| `plot_bias_split.py` | Bias-error time series and bias-magnitude sweep (`fig_bias_4x1.*`, `fig_bias_sweep_3x1.*`). |
| `plot_iso_noise_split.py` | Isotropic RMSE vs. gyroscope noise sweep (`fig_iso_noise_sweep_3x2.*`). |

The `plot_*_split.py` scripts only **replot** from cached arrays
(`cache_anisotropic.npz`, `cache_isotropic.npz`) — they do not re-run the
simulation. `run.py` is the only script that produces the caches. The article's
combined single-column figures are written directly by `run.py`
(`fig_comparison.*`, `fig_convergence.*`, `fig_noise_sweep.*`, `fig_bias*.*`,
`fig_iso_noise_sweep.*`, `fig_bessel_approx.*`); the `run.py flip` target
produces the two-panel `fig_convergence.*` (wrong-initialisation + settled flip).

### Verification and property checks

| File | Role |
|---|---|
| `check_equivariance.py` | Left-invariance (world frame) and body-frame equivariance, to machine precision. |
| `check_convergence_multi.py` | Recovery from 30°/90°/180° initial errors (`fig_convergence_multi.*`). |
| `check_bias_floor.py` | Constant-gyro-bias error-floor law and 1° crossover. |
| `check_antipodal_stress.py` | Sign-selection stress near the antipode across four scenarios. |

### Recorded-flight evaluation

Reproduces the two flight experiments. The flight logs are third-party data and
are **not** shipped here — see [Flight-data availability](#flight-data-availability).

| File | Role |
|---|---|
| `flight_data.py` | Loader/preprocessing for the flying-wing UAV log (`data/uav_flight.mat`). |
| `run_flight.py` | Runs the four filters on the UAV flight (MEKF as reference); prints the Table 3 deviations; writes `fig_flight_agreement.*`, `fig_flight_kappa.*`, `cache_flight.npz`. |
| `plot_flight_agreement_from_cache.py` | Replots `fig_flight_agreement.*` from `cache_flight.npz`. |
| `analyze_flight_dev.py` | Deviation statistics behind Table 3. |
| `dynon_data.py` | Loader/sync for the Dynon SkyView + iPhone-13 EFIS flight (`data/dynon/`). |
| `make_dynon_article_figs.py` | EFIS evaluation: `fig_dynon_roll.*` (Fig. 9), `fig_dynon_tilterr.*` (Fig. 10); prints the Table 4 tilt statistics. |
| `check_fair_2d.py` | Train-half two-parameter tuning selection for the EFIS comparison. |
| `check_fair_stats_air.py` | Airborne test-half statistics (tilt RMSE/median/p95 + heading-rate) for Table 4. |
| `check_kappa_audit.py` | Concentration-equilibrium audit for the flight evaluations. |

### On-target benchmark

`cbench/` contains the measured C benchmark of all four filters — scalar
operation counts and STM32F429 (Cortex-M4F, 180 MHz) DWT cycle counts behind
Tables 5 and 6, plus the machine-precision verification harness. See
[`cbench/README.md`](cbench/README.md).

## Requirements

- Python ≥ 3.8
- NumPy ≥ 1.20, SciPy ≥ 1.7, Matplotlib ≥ 3.5

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper's results

The simulation harness writes two cache files and the plot scripts read them.
Run in this order:

```bash
# 1. Full simulation (anisotropic + isotropic + Bessel validation).
#    Takes a few minutes on a modern laptop because the tuning sweep
#    re-optimises every filter at every noise and bias level.
python run.py

# 2. Regenerate the per-panel figures used in the paper.
python plot_bessel_split.py
python plot_comparison_split.py
python plot_convergence_split.py
python plot_noise_split.py
python plot_bias_split.py
python plot_iso_noise_split.py
```

You can also run individual stages of `run.py`:

```bash
python run.py anisotropic   # tracking, convergence, noise sweep, bias sweep
python run.py isotropic     # isotropic observation-noise sweep
python run.py flip          # settled 180° flip (needs cache_anisotropic.npz first)
python run.py bessel        # Bessel approximation validation only
python run.py all           # same as no argument
```

`fig_convergence.*` (Fig. 4: wrong-initialisation + settled flip) comes from the
`flip` target, so run `anisotropic` before `flip`.

All caches (`cache_*.npz`) and figures (`fig_*.pdf`, `fig_*.png`) are gitignored
— they are regenerated from source.

### Recorded-flight figures (require the third-party logs)

With the datasets in place (see below), run from the repository root:

```bash
python run_flight.py                       # UAV: Fig. 8 + Table 3
python make_dynon_article_figs.py          # EFIS: Fig. 9/10 + Table 4
```

### On-target benchmark

See [`cbench/README.md`](cbench/README.md) for building and running the C
benchmark (host op counts and STM32F429 cycle counts, Tables 5 and 6).

## Flight-data availability

The two recorded-flight experiments run on **third-party data that is not
redistributed with this repository**. The synthetic simulation and the on-target
benchmark need none of it. To reproduce the flight figures/tables, obtain the
logs from the cited works and place them under `data/` (git-ignored):

- **Flying-wing UAV** (Fig. 8, Table 3) — Zięba et al., *Aerospace* 2026, 13(3),
  240, <https://doi.org/10.3390/aerospace13030240> (**[29]**). Put the log at
  `data/uav_flight.mat` or set `ZETA_UAV_DATA`.
- **Dynon + iPhone-13 EFIS flight** (Fig. 9/10, Table 4) — Kaczyński & Rzucidło,
  *Sensors* 2026, 26(11), 3368, <https://doi.org/10.3390/s26113368> (**[30]**).
  Put `lot_pomiary.mat` and `Lot_Czajka.mat` in `data/dynon/` or set
  `DYNON_DATA_DIR`.

See [`data/README.md`](data/README.md) for the expected file formats. If a log is
missing, the loaders raise a clear error naming the dataset and its citation.

## Filter implementations

All four filters live in `run.py`:

- `ZetaFilter` — the proposed vMF natural-parameter filter. Exposes
  `predict`, `update`, `get_quaternion`, `get_concentration`. Antipodal
  switching is applied inside `update`.
- `MahonyFilter` — nonlinear complementary filter on SO(3). Exposes a single
  `update` (combined predict + correction) and `get_quaternion`.
- `MadgwickFilter` — numerical gradient-descent AHRS filter.
- `MEKFFilter` — multiplicative EKF with 6×6 error-state covariance. Exposes
  `predict`, `update`, `update_vector`, `update_joint`, `get_quaternion`.

`run_filter(...)` (also in `run.py`) is the common driver that runs any of the
four filters end-to-end on a synthetic trajectory and returns the angular
error series.

## References for the baseline filter implementations

The comparison filters and the QUEST measurement construction follow these
published descriptions:

- **`MahonyFilter`** follows Mahony, R.; Hamel, T.; Pflimlin, J.-M.
  *Nonlinear complementary filters on the special orthogonal group.*
  IEEE Trans. Autom. Control 2008, 53, 1203–1218.
  <https://doi.org/10.1109/TAC.2008.923738>

- **`MadgwickFilter`** follows Madgwick, S.O.H.; Harrison, A.J.L.;
  Vaidyanathan, R. *Estimation of IMU and MARG orientation using a gradient
  descent algorithm.* In Proceedings of the IEEE International Conference on
  Rehabilitation Robotics (ICORR), Zurich, Switzerland, 29 June–1 July 2011;
  pp. 1–7. <https://doi.org/10.1109/ICORR.2011.5975346>

- **`MEKFFilter`** follows Markley, F.L.; Crassidis, J.L. *Fundamentals of
  Spacecraft Attitude Determination and Control;* Space Technology Library
  vol. 33; Springer: New York, NY, USA, 2014.
  <https://doi.org/10.1007/978-1-4939-0802-8>

- **QUEST measurement construction** (used inside `ZetaFilter.update`) follows
  Shuster, M.D.; Oh, S.D. *Three-axis attitude determination from vector
  observations.* J. Guid. Control Dyn. 1981, 4, 70–77.
  <https://doi.org/10.2514/3.19717> — itself a solution to Wahba's problem:
  Wahba, G. *Problem 65-1: A least squares estimate of satellite attitude.*
  SIAM Rev. 1965, 7, 409. <https://doi.org/10.1137/1007077>

- The high-concentration asymptote of the vMF concentration ODE that underlies
  `ZetaFilter.predict` follows Tronarp, F.; Hostettler, R.; Särkkä, S.
  *Continuous-discrete von Mises–Fisher filtering on S² for reference vector
  tracking.* In Proceedings of the 21st International Conference on
  Information Fusion (FUSION), Cambridge, UK, 10–13 July 2018; pp. 1345–1352.
  <https://doi.org/10.23919/ICIF.2018.8455299>

## Flight-data sources

The recorded-flight evaluations use logs from these works (data not
redistributed here — see [Flight-data availability](#flight-data-availability)):

- **[29]** Zięba, W.; Rzucidło, P.; Wałek, Ł. *Design and Flight Tests of a Small
  Flying Wing UAV.* Aerospace 2026, 13(3), 240.
  <https://doi.org/10.3390/aerospace13030240>
- **[30]** Kaczyński, J.; Rzucidło, P. *A Concept for Smartphone-Based Emergency
  Flight Data Indication Systems in Light Aircraft.* Sensors 2026, 26(11), 3368.
  <https://doi.org/10.3390/s26113368>

## Acknowledgements

Anthropic Claude (Opus 4.7, accessed through the Claude Code CLI) was used to
augment the implementation of this simulation code and repository scaffolding.
All outputs were reviewed and verified by the authors against the underlying
derivations and numerical experiments. The authors take full responsibility for
the content of this repository.

## License

MIT — see `LICENSE`.
