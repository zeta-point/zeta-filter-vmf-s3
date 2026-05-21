# zeta-filter-vmf-s3

Reference implementation and numerical experiments for the **Zeta filter** — an
attitude estimator whose state is the natural parameter ζ = κμ ∈ ℝ⁴ of the von
Mises–Fisher (vMF) distribution on the unit-quaternion sphere S³.

This repository contains the simulation code that reproduces every figure in
the accompanying paper. The filter is compared against the Mahony complementary
filter, the Madgwick gradient-descent filter, and the multiplicative extended
Kalman filter (MEKF) under both anisotropic and isotropic observation noise,
with bias and noise sweeps.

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
simulation. `run.py` is the only script that produces the caches.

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
python run.py bessel        # Bessel approximation validation only
python run.py all           # same as no argument
```

All caches (`cache_*.npz`) and figures (`fig_*.pdf`, `fig_*.png`) are gitignored
— they are regenerated from source.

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

## Acknowledgements

Anthropic Claude (Opus 4.7, accessed through the Claude Code CLI) was used to
augment the implementation of this simulation code and repository scaffolding.
All outputs were reviewed and verified by the authors against the underlying
derivations and numerical experiments. The authors take full responsibility for
the content of this repository.

## License

MIT — see `LICENSE`.
