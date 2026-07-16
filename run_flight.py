"""Run the four attitude filters on the recorded UAV flight.

No attitude ground truth is available in the log, so the MEKF — the
highest-fidelity estimator of the four, with noise parameters estimated from
the data and a gyro-bias state — serves as the reference. Each lightweight
filter's single tuning parameter is consistency-calibrated on a decimated
stream (minimizing deviation from the reference), then the full-rate run is
evaluated. The Zeta filter's concentration trace is additionally checked
against its predicted equilibrium.

Outputs: fig_flight_overview, fig_flight_agreement, fig_flight_kappa (+ console
summary, cache_flight.npz).
"""
import numpy as np
from numpy.linalg import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run as sim
from flight_data import load_flight

plt.rcParams.update({'font.size': 12, 'lines.linewidth': 1.0})


def estimate_noise(f):
    """White-noise levels from high-frequency residuals (0.5 s highpass)."""
    dt = f["dt"]
    k = int(0.5 / dt)
    kern = np.ones(k) / k

    def hf(x):
        return x - np.convolve(x, kern, "same")

    gvar = np.mean([np.var(hf(f["omega"][:, i])) for i in range(3)])
    an = f["acc"] / norm(f["acc"], axis=1, keepdims=True)
    avar = np.mean([np.var(hf(an[:, i])) for i in range(3)])
    mvar = np.mean([np.var(hf(f["mag"][:, i])) for i in range(3)])
    return gvar * dt, np.sqrt(avar), np.sqrt(mvar)


def run_one(kind, param, stream, noise):
    """Run a single filter over (t, omega, acc, mag); return quaternions
    (and kappa for zeta)."""
    t, omega, acc, mag, g_ref, m_ref, dt = stream
    sigma_g2, sigma_a, sigma_m = noise
    N = len(t)
    qs = np.zeros((N, 4))
    kap = np.zeros(N)
    wa, wm = 1 / sigma_a**2, 1 / sigma_m**2

    if kind == "zeta":
        filt = sim.ZetaFilter(sigma_g_sq=sigma_g2)
        for i in range(N):
            if i > 0:
                filt.predict(omega[i], dt)
            qq = sim.quest([acc[i], mag[i]], [g_ref, m_ref], [wa, wm])
            kobs = param * sim.kappa_obs_fisher([acc[i], mag[i]], [wa, wm])
            filt.update(kobs * qq)
            qs[i] = filt.get_quaternion()
            kap[i] = filt.get_concentration()
    elif kind == "mahony":
        filt = sim.MahonyFilter(kp=param, ki=0.0)
        for i in range(N):
            filt.update(omega[i], acc[i], mag[i], g_ref, m_ref, dt)
            qs[i] = filt.get_quaternion()
    elif kind == "madgwick":
        filt = sim.MadgwickFilter(beta=param)
        for i in range(N):
            filt.update(omega[i], acc[i], mag[i], g_ref, m_ref, dt)
            qs[i] = filt.get_quaternion()
    elif kind == "mekf":
        filt = sim.MEKFFilter(sigma_g_sq=sigma_g2, sigma_a=sigma_a,
                              sigma_m=sigma_m, sigma_bg_sq=1e-8)
        for i in range(N):
            filt.update(omega[i], acc[i], mag[i], g_ref, m_ref, dt)
            qs[i] = filt.get_quaternion()
    return qs, kap


def rms_dev(qa, qb, skip):
    d = np.array([sim.quat_error_angle(qa[i], qb[i])
                  for i in range(skip, len(qa))])
    return np.degrees(np.sqrt(np.mean(d ** 2)))


def main():
    f = load_flight()
    t, dt = f["t"], f["dt"]
    stream_full = (t, f["omega"], f["acc"], f["mag"], f["g_ref"], f["m_ref"], dt)
    noise = estimate_noise(f)
    print(f"estimated noise: sigma_g2={noise[0]:.2e} rad^2/s, "
          f"sigma_a={noise[1]:.4f}, sigma_m={noise[2]:.4f}")

    # ---- reference: MEKF with bias state, full rate ----
    print("reference MEKF (full rate)...", flush=True)
    q_ref, _ = run_one("mekf", None, stream_full, noise)

    # ---- consistency calibration on a 50 Hz decimated stream ----
    dec = slice(0, len(t), 2)
    stream_dec = (t[dec], f["omega"][dec], f["acc"][dec], f["mag"][dec],
                  f["g_ref"], f["m_ref"], dt * 2)
    q_ref_dec = q_ref[dec]
    skip_dec = int(30 / (dt * 2))

    grids = {
        "zeta": [0.033, 0.1, 1/3, 1.0, 3.0],
        "mahony": [0.1, 0.3, 1.0, 3.0, 10.0],
        "madgwick": [0.005, 0.015, 0.05, 0.15, 0.5],
    }
    best = {}
    for kind, grid in grids.items():
        scores = []
        for p in grid:
            q_c, _ = run_one(kind, p, stream_dec, noise)
            scores.append(rms_dev(q_c, q_ref_dec, skip_dec))
            print(f"  [{kind}] {p:g} -> {scores[-1]:.2f} deg", flush=True)
        best[kind] = grid[int(np.argmin(scores))]
    print("calibrated:", best)

    # ---- final full-rate runs ----
    print("full-rate runs...", flush=True)
    q_z, kap = run_one("zeta", best["zeta"], stream_full, noise)
    q_m, _ = run_one("mahony", best["mahony"], stream_full, noise)
    q_d, _ = run_one("madgwick", best["madgwick"], stream_full, noise)

    N = len(t)
    skip = int(30 / dt)
    dev = {}
    for name, qs in [("Zeta", q_z), ("Mahony", q_m), ("Madgwick", q_d)]:
        dev[name] = np.array([np.degrees(sim.quat_error_angle(q_ref[i], qs[i]))
                              for i in range(N)])

    print("\nRMS deviation from MEKF reference (after 30 s):")
    for name, d in dev.items():
        rms = np.sqrt(np.mean(d[skip:]**2))
        p95 = np.percentile(d[skip:], 95)
        print(f"  {name:9s}: RMS {rms:5.2f} deg   p95 {p95:5.2f} deg")

    # tilt-only deviation (gravity direction difference)
    print("tilt-only RMS deviation:")
    for name, qs in [("Zeta", q_z), ("Mahony", q_m), ("Madgwick", q_d)]:
        tl = np.zeros(N - skip)
        for i in range(skip, N):
            gk = sim.quat_rotate(sim.quat_conj(q_ref[i]), f["g_ref"])
            gf = sim.quat_rotate(sim.quat_conj(qs[i]), f["g_ref"])
            tl[i - skip] = np.degrees(np.arccos(np.clip(gf @ gk, -1, 1)))
        print(f"  {name:9s}: RMS {np.sqrt(np.mean(tl**2)):5.2f} deg")

    # kappa equilibrium check
    wa, wm = 1 / noise[1]**2, 1 / noise[2]**2
    kobs_nom = best["zeta"] * sim.kappa_obs_fisher([f["g_ref"], f["m_ref"]],
                                                   [wa, wm])
    kappa_eq = np.sqrt(kobs_nom / ((2/3) * noise[0] * dt))
    print(f"\nkappa_obs nominal = {kobs_nom:.0f}, predicted kappa_eq = "
          f"{kappa_eq:.0f}, observed median = {np.median(kap[skip:]):.0f}")

    # antipodal bookkeeping: QUEST pins q_w >= 0, so every sample with the
    # estimate on the negative-scalar sheet is a cycle where the sign
    # selection re-signed the measurement
    neg = np.mean(q_z[:, 0] < 0)
    print(f"negative-sheet dwell (sign selection active): {100*neg:.1f}% "
          f"of update cycles")

    gs = np.interp(t, f["gps"]["t"] - f["gps"]["t"][0] + f["t"][0],
                   f["gps"]["gs"])

    # ---------------- figures ----------------
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t, np.degrees(f["omega"][:, 0]), 'r-', label='p', alpha=0.8)
    axes[0].plot(t, np.degrees(f["omega"][:, 1]), 'g-', label='q', alpha=0.8)
    axes[0].plot(t, np.degrees(f["omega"][:, 2]), 'b-', label='r', alpha=0.8)
    axes[0].set_ylabel('gyro (deg/s)'); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(t, f["acc"]); axes[1].set_ylabel('accel (g)')
    axes[1].grid(alpha=0.3)
    axes[2].plot(t, gs, 'k-')
    axes[2].set_ylabel('GPS gs (m/s)'); axes[2].set_xlabel('time (s)')
    axes[2].grid(alpha=0.3)
    fig.suptitle('Recorded flight — sensor overview')
    plt.tight_layout()
    plt.savefig('fig_flight_overview.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_flight_overview.png', dpi=150, bbox_inches='tight')

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    for name, color in [("Zeta", 'b'), ("Mahony", 'r'), ("Madgwick", 'm')]:
        ax.plot(t, dev[name], color, alpha=0.7,
                label=f'{name} (RMS {np.sqrt(np.mean(dev[name][skip:]**2)):.2f}°)')
    ax.set_xlabel('time (s)'); ax.set_ylabel('angle to MEKF (deg)')
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.1)
    ax.legend(); ax.grid(alpha=0.3, which='both')
    ax.set_title('Deviation from the MEKF reference — recorded flight')
    plt.tight_layout()
    plt.savefig('fig_flight_agreement.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_flight_agreement.png', dpi=150, bbox_inches='tight')

    fig, ax = plt.subplots(1, 1, figsize=(10, 3.2))
    ax.plot(t, kap, 'b-')
    ax.axhline(kappa_eq, color='r', ls='--',
               label=fr'predicted $\kappa_{{eq}} \approx {kappa_eq:.0f}$')
    ax.set_xlabel('time (s)'); ax.set_ylabel(r'$\kappa = \|\zeta\|$')
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_title('Zeta filter concentration — recorded flight')
    plt.tight_layout()
    plt.savefig('fig_flight_kappa.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_flight_kappa.png', dpi=150, bbox_inches='tight')

    print("\nsaved: fig_flight_overview / fig_flight_agreement / fig_flight_kappa")

    np.savez('cache_flight.npz', t=t, q_z=q_z, q_m=q_m, q_d=q_d, q_k=q_ref,
             kap=kap, dev_zeta=dev["Zeta"], dev_mahony=dev["Mahony"],
             dev_madgwick=dev["Madgwick"], sigma_g2=noise[0],
             sigma_a=noise[1], sigma_m=noise[2], kappa_eq=kappa_eq,
             best_zeta=best["zeta"], best_mahony=best["mahony"],
             best_madgwick=best["madgwick"])


if __name__ == "__main__":
    main()
