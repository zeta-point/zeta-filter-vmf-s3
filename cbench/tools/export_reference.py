#!/usr/bin/env python3
"""Export the reference sensor stream + per-step Python filter states to CSV.

The CSV is the verification contract for the C implementations: identical
inputs, per-step expected outputs. Uses the canonical simulation code
(simulation/run.py) with fixed, round parameter values (no tuning):

    zeta:     kappa_scale = 1.0  (pure theory value, Fisher-matched kappa_obs)
    mahony:   kp = 8.0, ki = 0.0
    madgwick: beta = 0.13        (finite-difference variant, as in Python)
    mekf:     r_scale = 1.0

Usage: python3 export_reference.py [output.csv] [path-to-simulation-dir]
"""
import sys
import os

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "reference.csv")
SIM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "simulation")
sys.path.insert(0, os.path.abspath(SIM))

import numpy as np  # noqa: E402
from run import (generate_trajectory, simulate_sensors, quest,  # noqa: E402
                 kappa_obs_fisher, ZetaFilter, MahonyFilter,
                 MadgwickFilter, MEKFFilter)

DURATION, DT = 30.0, 0.01
SIGMA_G2, SIGMA_A, SIGMA_M = 1e-4, 0.002, 0.03
SEED = 42

np.random.seed(SEED)
t, q_true, omega_true = generate_trajectory(DURATION, DT)
omega, accel, mag, g_w, m_w = simulate_sensors(
    t, q_true, omega_true, SIGMA_G2, SIGMA_A, SIGMA_M)

N = len(t)
wa, wm = 1 / SIGMA_A**2, 1 / SIGMA_M**2

zf = ZetaFilter(sigma_g_sq=SIGMA_G2)
mh = MahonyFilter(kp=8.0, ki=0.0)
mw = MadgwickFilter(beta=0.13)
mk = MEKFFilter(sigma_g_sq=SIGMA_G2, sigma_a=SIGMA_A, sigma_m=SIGMA_M)

cols = (["t"], ["wx", "wy", "wz"], ["ax", "ay", "az"], ["mx", "my", "mz"],
        ["qt0", "qt1", "qt2", "qt3"], ["qq0", "qq1", "qq2", "qq3"], ["kobs"],
        ["zq0", "zq1", "zq2", "zq3"], ["zk"],
        ["mq0", "mq1", "mq2", "mq3"],
        ["dq0", "dq1", "dq2", "dq3"],
        ["kq0", "kq1", "kq2", "kq3"])
header = ",".join(c for group in cols for c in group)

rows = np.zeros((N, 36))
for i in range(N):
    if i > 0:
        zf.predict(omega[i], DT)
    qq = quest([accel[i], mag[i]], [g_w, m_w], [wa, wm])
    kobs = kappa_obs_fisher([accel[i], mag[i]], [wa, wm])  # scale = 1.0
    zf.update(kobs * qq)

    mh.update(omega[i], accel[i], mag[i], g_w, m_w, DT)
    mw.update(omega[i], accel[i], mag[i], g_w, m_w, DT)
    mk.update(omega[i], accel[i], mag[i], g_w, m_w, DT)

    rows[i] = np.concatenate([
        [t[i]], omega[i], accel[i], mag[i], q_true[i],
        qq, [kobs], zf.zeta.copy(), [zf.get_concentration()],
        mh.get_quaternion(), mw.get_quaternion(), mk.get_quaternion()])

np.savetxt(OUT, rows, delimiter=",", header=header, comments="",
           fmt="%.17g")
print(f"wrote {OUT}: {N} rows, {rows.shape[1]} cols")
print(f"final zeta kappa = {zf.get_concentration():.1f}")
