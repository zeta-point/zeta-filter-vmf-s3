#!/usr/bin/env python3
"""Numerical verification of the Zeta filter's frame equivariance (X2).

Left-invariance (reference-frame rotation): rotating the world frame by a
fixed unit quaternion u -- references r_i -> R(u) r_i, initial state
zeta_0 -> u (x) zeta_0 -- must map the filter trajectory to
u (x) zeta(t) at every step, to machine precision.

Body-frame equivariance (right multiplication): remounting the sensors by a
fixed rotation v -- body measurements b -> R(v)^T b, gyro omega -> R(v)^T
omega, initial state zeta_0 -> zeta_0 (x) v -- must map the trajectory to
zeta(t) (x) v.

Both properties together make the attitude-error dynamics trajectory-
independent (the basis of the uniform contraction rate in Section 6).

This is the gate for the left-invariance claims in the abstract, the
Section 1 bullet, and the Section 6 remark: if this script fails, those
claims must not be made.
"""
import numpy as np
from numpy.linalg import norm
import run as sim


def run_zeta(omega_seq, accel_seq, mag_seq, g_ref, m_ref, w_a, w_m,
             zeta0, dt):
    """Run the Zeta filter (predict + QUEST/Fisher update) from zeta0."""
    f = sim.ZetaFilter(sigma_g_sq=1e-4)
    f.zeta = zeta0.copy()
    traj = np.zeros((len(omega_seq), 4))
    for i in range(len(omega_seq)):
        if i > 0:
            f.predict(omega_seq[i], dt)
        q_obs = sim.quest([accel_seq[i], mag_seq[i]], [g_ref, m_ref],
                          [w_a, w_m])
        k_obs = sim.kappa_obs_fisher([accel_seq[i], mag_seq[i]], [w_a, w_m])
        f.update(k_obs * q_obs)
        traj[i] = f.zeta
    return traj


def main():
    np.random.seed(7)
    dt = 0.01
    t, q_true, omega_true = sim.generate_trajectory(5.0, dt)
    om, ac, mg, g_ref, m_ref = sim.simulate_sensors(
        t, q_true, omega_true, 1e-4, 0.002, 0.03)
    w_a, w_m = 1.0 / 0.002**2, 1.0 / 0.03**2

    # Nontrivial initial state (attitude + finite concentration)
    q0 = sim.quat_from_axis_angle(np.array([1.0, 2.0, -1.0]), 1.1)
    zeta0 = 500.0 * q0

    base = run_zeta(om, ac, mg, g_ref, m_ref, w_a, w_m, zeta0, dt)

    # ------------------------------------------------------------------
    # 1. LEFT-INVARIANCE: rotate the world frame by random unit quaternion u
    # ------------------------------------------------------------------
    rng = np.random.default_rng(123)
    u = sim.quat_normalize(rng.standard_normal(4))

    g_ref_rot = sim.quat_rotate(u, g_ref)
    m_ref_rot = sim.quat_rotate(u, m_ref)
    zeta0_rot = sim.quat_mult(u, zeta0)          # left multiplication

    rot = run_zeta(om, ac, mg, g_ref_rot, m_ref_rot, w_a, w_m,
                   zeta0_rot, dt)

    expected = np.array([sim.quat_mult(u, base[i]) for i in range(len(base))])
    # QUEST sign is arbitrary per step BEFORE sign selection; after the
    # filter's antipodal selection the trajectory sign is anchored by the
    # prior, so the states must agree exactly (not just up to sign).
    err_left = np.max(norm(rot - expected, axis=1) / (norm(expected, axis=1)))
    print(f"LEFT  (world-frame rotation):  max relative error = {err_left:.3e}")

    # ------------------------------------------------------------------
    # 2. BODY-FRAME EQUIVARIANCE: remount sensors by random rotation v
    # ------------------------------------------------------------------
    v = sim.quat_normalize(rng.standard_normal(4))
    Rv_T = lambda x: sim.quat_rotate(sim.quat_conj(v), x)

    om_v = np.array([Rv_T(om[i]) for i in range(len(om))])
    ac_v = np.array([Rv_T(ac[i]) for i in range(len(ac))])
    mg_v = np.array([Rv_T(mg[i]) for i in range(len(mg))])
    zeta0_v = sim.quat_mult(zeta0, v)            # right multiplication

    bod = run_zeta(om_v, ac_v, mg_v, g_ref, m_ref, w_a, w_m, zeta0_v, dt)
    expected_v = np.array([sim.quat_mult(base[i], v) for i in range(len(base))])
    err_right = np.max(norm(bod - expected_v, axis=1) / norm(expected_v, axis=1))
    print(f"RIGHT (body-frame remounting): max relative error = {err_right:.3e}")

    # ------------------------------------------------------------------
    # 3. kappa_obs frame independence (both sides)
    # ------------------------------------------------------------------
    i = len(t) // 2
    k0 = sim.kappa_obs_fisher([ac[i], mg[i]], [w_a, w_m])
    kv = sim.kappa_obs_fisher([Rv_T(ac[i]), Rv_T(mg[i])], [w_a, w_m])
    print(f"kappa_obs body-rotation invariance: |dk|/k = {abs(k0-kv)/k0:.3e}")

    tol = 1e-9
    ok = err_left < tol and err_right < tol and abs(k0 - kv) / k0 < tol
    print("\nPASS: filter is left-invariant and body-frame equivariant "
          "(machine precision)" if ok else "\nFAIL: equivariance violated")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
