#!/usr/bin/env python3
"""Antipodal switching stress test (X1).

Adversarial scenarios probing whether the sign-selection mechanism can
chatter or stall the filter near the antipode:

  A. init 180 deg off; measurement error alternates +179/-179 deg about a
     fixed axis every sample (the reviewer scenario: 'measurements
     constantly switching from -179 to 179 error').
  B. measurements exactly at the antipode of the truth, plus small noise:
     the sign selection at the cut locus is a coin flip each step.
  C. sign-flip chatter: measurement error alternates +/-90 deg in SO(3),
     straddling neither hemisphere consistently, for 100 cycles, then
     clean measurements resume.
  D. scenario A at the 16.7 Hz flight rate instead of 100 Hz.

Geometry prediction: +179 and -179 deg rotations about one axis are only
2 deg apart in SO(3); their quaternions are near-antipodal in R^4, which is
exactly the double-cover redundancy the sign selection removes. Scenario A
should therefore converge to the measurement cluster without stalling, and
B should exit the cut locus in one update (tan theta+ = 1/rho for either
sign choice).
"""
import numpy as np
from numpy.linalg import norm
import run as sim

SIGMA_G2 = 1e-4
SIGMA_A, SIGMA_M = 0.002, 0.03
W_A, W_M = 1.0 / SIGMA_A**2, 1.0 / SIGMA_M**2
G_REF = np.array([0.0, 0.0, -1.0])
M_REF = np.array([0.2, 0.0, -0.4]) / norm(np.array([0.2, 0.0, -0.4]))
AXIS = np.array([0.0, 0.0, 1.0])   # error axis for the alternating scenarios


def zeta_obs_from_error(q_true, err_deg, axis, noise=0.0, rng=None):
    """Build a QUEST-equivalent observation quaternion at a given SO(3)
    error from the truth (plus optional small random tangent noise)."""
    dq = sim.quat_from_axis_angle(axis, np.radians(err_deg))
    q_obs = sim.quat_mult(q_true, dq)
    if noise > 0.0 and rng is not None:
        tangent = rng.standard_normal(3) * np.radians(noise)
        a = norm(tangent)
        if a > 1e-12:
            q_obs = sim.quat_mult(q_obs, sim.quat_from_axis_angle(tangent, a))
    # QUEST returns arbitrary global sign; emulate by randomizing it
    if rng is not None and rng.random() < 0.5:
        q_obs = -q_obs
    return sim.quat_normalize(q_obs)


def run_scenario(name, dt, n_steps, err_pattern, noise_deg, seed=3):
    """err_pattern(i) -> SO(3) error angle (deg) of measurement i."""
    rng = np.random.default_rng(seed)
    q_true = sim.quat_from_axis_angle(np.array([1.0, 0.5, -0.3]), 0.7)

    f = sim.ZetaFilter(sigma_g_sq=SIGMA_G2)
    # init 180 deg off with 1% of equilibrium concentration (article protocol)
    q_wrong = sim.quat_mult(q_true, sim.quat_from_axis_angle(AXIS, np.pi))
    k_obs_nom = sim.kappa_obs_fisher(
        [sim.quat_rotate(sim.quat_conj(q_true), G_REF),
         sim.quat_rotate(sim.quat_conj(q_true), M_REF)], [W_A, W_M])
    k_eq = np.sqrt(k_obs_nom / ((2.0 / 3.0) * SIGMA_G2 * dt))
    f.zeta = 0.01 * k_eq * q_wrong

    errs = np.zeros(n_steps)
    switches = 0
    for i in range(n_steps):
        if i > 0:
            f.predict(np.zeros(3), dt)      # static truth: worst case, no
                                            # trajectory information at all
        e_deg = err_pattern(i)
        q_obs = zeta_obs_from_error(q_true, e_deg, AXIS, noise_deg, rng)
        pre = np.dot(f.zeta, k_obs_nom * q_obs)
        if pre < 0:
            switches += 1
        f.update(k_obs_nom * q_obs)
        errs[i] = np.degrees(sim.quat_error_angle(q_true, f.get_quaternion()))

    # steady-state error over the last half vs the measurement offset itself
    tail = errs[n_steps // 2:]
    exit90 = np.argmax(errs < 90.0) if np.any(errs < 90.0) else -1
    print(f"[{name}]")
    print(f"  error: start {errs[0]:7.2f} deg -> after 1 update "
          f"{errs[min(1, n_steps-1)]:7.2f} -> tail mean {tail.mean():7.2f} "
          f"(tail max {tail.max():.2f})")
    print(f"  updates with sign flip fired: {switches}/{n_steps}; "
          f"first step below 90 deg error: {exit90}")
    return errs


def main():
    print("Antipodal stress test -- static truth, adversarial measurements\n")

    # A. alternating +/-179 deg measurement error, 100 Hz
    run_scenario("A: +/-179 deg alternating, 100 Hz", 0.01, 400,
                 lambda i: 179.0 if i % 2 == 0 else -179.0, noise_deg=0.5)

    # B. exact antipodal measurements + noise (cut-locus coin flip)
    run_scenario("B: exact 180 deg measurements + 0.5 deg noise", 0.01, 400,
                 lambda i: 180.0, noise_deg=0.5)

    # C. +/-90 deg chatter for 100 cycles, then clean measurements
    run_scenario("C: +/-90 deg chatter 100 cycles, then clean", 0.01, 400,
                 lambda i: (90.0 if i % 2 == 0 else -90.0) if i < 100 else 0.0,
                 noise_deg=0.5)

    # D. scenario A at the 16.7 Hz flight rate
    run_scenario("D: +/-179 deg alternating, 16.7 Hz", 0.06, 100,
                 lambda i: 179.0 if i % 2 == 0 else -179.0, noise_deg=0.5)

    print("\nReading: in A/D the +/-179 streams are 2 deg apart as rotations,")
    print("so the filter should settle at ~179 deg from truth = ~0-1 deg from")
    print("the measurement cluster (measurements ARE the antipode: the filter")
    print("believes them, correctly). In B the one-step exit tan=1/rho puts")
    print("the estimate near the measurement immediately; no oscillation. In")
    print("C the contradictory chatter averages out (zeta sums vectors) and")
    print("clean recovery follows.")


if __name__ == '__main__':
    main()
