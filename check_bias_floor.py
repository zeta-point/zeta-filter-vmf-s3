#!/usr/bin/env python3
"""Bias floor law for the Zeta filter (X4).

Theory (from the Section 6 contraction lemma): a constant gyro bias b
drifts the quaternion-space misalignment by ~||b||dt/2 per cycle, and the
update contracts tan(theta) by 1/(1+rho). Balancing the two gives a
stationary SO(3) error floor, linear in the bias:

    Theta_floor ~= ||b|| * dt / rho = ||b|| * sqrt(dt / (alpha sigma_g^2 kappa_obs))

This script:
  1. verifies stationarity (RMSE over two disjoint late windows agrees),
     i.e. the bias error is a bounded floor, not a drift;
  2. fits the constant c in Theta_floor = c * ||b|| * sqrt(dt/(alpha
     sigma_g^2 kappa_obs)) over a bias sweep (theory-scale c ~ 1);
  3. reports the bias at which the floor crosses 1 deg.

Zeta filter runs with the theoretical kappa_obs (scale 1, parameter-free),
matching the article's fixed-weight story. Long runs (120 s) so the floor,
not the transient, dominates.
"""
import numpy as np
from numpy.linalg import norm
import run as sim

SIGMA_G2 = 1e-4
SIGMA_A, SIGMA_M = 0.002, 0.03
DT = 0.01
ALPHA = 2.0 / 3.0
DUR = 120.0

W_A, W_M = 1.0 / SIGMA_A**2, 1.0 / SIGMA_M**2


def run_zeta_bias(bias_vec, seed=42):
    np.random.seed(seed)
    t, q_true, omega_true = sim.generate_trajectory(DUR, DT)
    om, ac, mg, gw, mw = sim.simulate_sensors(
        t, q_true, omega_true, SIGMA_G2, SIGMA_A, SIGMA_M,
        gyro_bias=bias_vec)
    errs, _ = sim.run_filter(t, q_true, om, ac, mg, gw, mw,
                             'zeta', {'kappa_scale': 1.0},
                             SIGMA_A, SIGMA_M, SIGMA_G2)
    return errs


def main():
    # nominal kappa_obs from the reference geometry (as in run.py)
    gw = np.array([0.0, 0.0, -1.0])
    mw = np.array([0.2, 0.0, -0.4]); mw = mw / norm(mw)
    kappa_obs = sim.kappa_obs_fisher([gw, mw], [W_A, W_M])
    scale = np.sqrt(DT / (ALPHA * SIGMA_G2 * kappa_obs))
    print(f"kappa_obs (theory) = {kappa_obs:.1f}, "
          f"sqrt(dt/(alpha sg2 kobs)) = {scale:.4f} s^... (dimensionless map)")

    bias_dir = np.array([1.0, -0.5, 0.8]); bias_dir /= norm(bias_dir)
    bias_mags_deg = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])

    print(f"\n{'bias(deg/s)':>12} {'floor_w1(deg)':>14} {'floor_w2(deg)':>14} "
          f"{'stationary?':>12} {'pred(c=1)':>10} {'c_fit':>7}")
    floors, preds = [], []
    for bmag_deg in bias_mags_deg:
        b = np.radians(bmag_deg) * bias_dir
        errs = run_zeta_bias(b)
        n = len(errs)
        # noise floor without bias is ~0.6 deg; subtract in quadrature to
        # isolate the bias-induced component
        w1 = errs[n // 3: 2 * n // 3]
        w2 = errs[2 * n // 3:]
        r1 = np.sqrt(np.mean(w1**2))
        r2 = np.sqrt(np.mean(w2**2))
        stationary = abs(r1 - r2) / max(r1, r2) < 0.15
        pred = np.degrees(np.radians(bmag_deg) * scale)  # c = 1 prediction
        # bias-only component (quadrature-subtract the 0-bias noise floor)
        floors.append((r1 + r2) / 2)
        preds.append(pred)
        c_fit = np.sqrt(max(((r1 + r2) / 2)**2 - 0.60**2, 1e-9)) / max(pred, 1e-9)
        print(f"{bmag_deg:12.2f} {r1:14.3f} {r2:14.3f} {str(stationary):>12} "
              f"{pred:10.3f} {c_fit:7.2f}")

    floors = np.array(floors); preds = np.array(preds)
    # fit c on the bias-dominated points (>= 0.5 deg/s), noise floor removed
    mask = bias_mags_deg >= 0.5
    comp = np.sqrt(np.clip(floors[mask]**2 - 0.60**2, 1e-9, None))
    c = float(np.sum(comp * preds[mask]) / np.sum(preds[mask]**2))
    print(f"\nFitted constant c = {c:.2f} "
          f"(floor = c * ||b|| * sqrt(dt/(alpha sigma_g^2 kappa_obs)))")

    # bias where the bias-induced floor alone crosses 1 deg
    b_1deg = np.radians(1.0) / (c * scale)
    print(f"Bias-induced floor crosses 1 deg at ||b|| ~= "
          f"{np.degrees(b_1deg):.2f} deg/s")
    # linearity check: correlation of floor component vs bias
    r = np.corrcoef(np.degrees(np.radians(bias_mags_deg[mask])),
                    comp)[0, 1]
    print(f"Linearity of bias-induced floor over sweep: r = {r:.4f}")


if __name__ == '__main__':
    main()
