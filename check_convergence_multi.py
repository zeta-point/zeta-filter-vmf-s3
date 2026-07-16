"""Convergence from initial attitude errors of 30/90/180 deg (R2 request).

Reports time to first reach (and stay below, for 1 s) a 2 deg error for each
filter, using the baseline anisotropic configuration and the same
initialization protocol as Fig. 3 (Zeta/MEKF at 1% equilibrium certainty).

Also produces fig_convergence_multi.pdf/.png: Zeta-only recovery transients
for the three initial errors on a logarithmic error axis, where the uniform
per-cycle contraction rate of Section 6 appears as parallel slopes.

Baseline tuned parameters (2-DOF protocol: gain + magnetometer weight) are
read from cache_anisotropic.npz if available, else the defaults below.
"""
import numpy as np
from numpy.linalg import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run as sim

DUR, DT = 30.0, 0.01
SG2, SA, SM = 1e-4, 0.002, 0.03
SEED = 42
KAPPA_SCALE = 1.0  # theory value; kappa_obs = 4*lambda_min(F)
# Baseline anisotropic 2-DOF winners (gain + magnetometer weight protocol)
KP, BETA, RSCALE = 30.08, 0.180, 1.22
WM_MAH, WM_MAD = 0.10, 0.03
try:
    _c = np.load('cache_anisotropic.npz')
    for _k, _g in [('tuned_kp', 'KP'), ('tuned_beta', 'BETA'),
                   ('tuned_rscale', 'RSCALE'), ('tuned_wm_mahony', 'WM_MAH'),
                   ('tuned_wm_madgwick', 'WM_MAD')]:
        if _k in _c:
            globals()[_g] = float(_c[_k])
    print(f"tuned params from cache: kp={KP:.3f} w={WM_MAH:.3f}, "
          f"beta={BETA:.4f} w={WM_MAD:.3f}, rscale={RSCALE:.3f}")
except FileNotFoundError:
    pass

plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
})

np.random.seed(SEED)
t, q_true, om_true = sim.generate_trajectory(DUR, DT)
om, ac, mg, gw, mw = sim.simulate_sensors(t, q_true, om_true, SG2, SA, SM)
N = len(t)
wa, wm = 1 / SA**2, 1 / SM**2

kobs_nom = KAPPA_SCALE * sim.kappa_obs_fisher([gw, mw], [wa, wm])
kappa_eq = np.sqrt(kobs_nom / ((2/3) * SG2 * DT))

axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)

print(f"kappa_eq = {kappa_eq:.0f}, kappa_0 = {0.01*kappa_eq:.0f}")
print(f"{'init err':>9s} {'Zeta':>8s} {'Mahony':>8s} {'Madgwick':>9s} {'MEKF':>8s}   (s to stay < 2 deg)")

zeta_traces = {}

for err_deg in [30.0, 90.0, 180.0]:
    q_wrong0 = sim.quat_from_axis_angle(axis, np.radians(err_deg))
    q_wrong = sim.quat_mult(q_true[0], q_wrong0)

    zf = sim.ZetaFilter(sigma_g_sq=SG2)
    zf.zeta = 0.01 * kappa_eq * q_wrong
    mh = sim.MahonyFilter(kp=KP, ki=0.0, w_mag=WM_MAH); mh.q = q_wrong.copy()
    md = sim.MadgwickFilter(beta=BETA, w_mag=WM_MAD); md.q = q_wrong.copy()
    mk = sim.MEKFFilter(sigma_g_sq=SG2, sigma_a=SA*np.sqrt(RSCALE),
                        sigma_m=SM*np.sqrt(RSCALE))
    mk.q = q_wrong.copy()
    mk.P[:3, :3] = np.eye(3) * 100.0  # ~1% certainty (100x trace)

    errs = {k: np.zeros(N) for k in ["zeta", "mahony", "madgwick", "mekf"]}
    for i in range(N):
        if i > 0:
            zf.predict(om[i], DT)
        qq = sim.quest([ac[i], mg[i]], [gw, mw], [wa, wm])
        kobs = KAPPA_SCALE * sim.kappa_obs_fisher([ac[i], mg[i]], [wa, wm])
        zf.update(kobs * qq)
        mh.update(om[i], ac[i], mg[i], gw, mw, DT)
        md.update(om[i], ac[i], mg[i], gw, mw, DT)
        mk.update(om[i], ac[i], mg[i], gw, mw, DT)
        errs["zeta"][i] = np.degrees(sim.quat_error_angle(q_true[i], zf.get_quaternion()))
        errs["mahony"][i] = np.degrees(sim.quat_error_angle(q_true[i], mh.get_quaternion()))
        errs["madgwick"][i] = np.degrees(sim.quat_error_angle(q_true[i], md.get_quaternion()))
        errs["mekf"][i] = np.degrees(sim.quat_error_angle(q_true[i], mk.get_quaternion()))

    def settle(e):
        hold = int(1.0 / DT)
        for i in range(N - hold):
            if np.all(e[i:i+hold] < 2.0):
                return t[i]
        return np.nan

    print(f"{err_deg:8.0f}° {settle(errs['zeta']):8.2f} {settle(errs['mahony']):8.2f} "
          f"{settle(errs['madgwick']):9.2f} {settle(errs['mekf']):8.2f}")
    zeta_traces[err_deg] = errs["zeta"].copy()

# ---------------------------------------------------------------------------
# Zeta-only figure: recovery transients on log scale (uniform-rate signature)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(6.0, 3.4))
T_SHOW = 1.5
n_show = int(T_SHOW / DT) + 1
styles = {30.0: ('#1f77b4', '-'), 90.0: ('#2ca02c', '--'),
          180.0: ('#d62728', '-.')}
for err_deg in [30.0, 90.0, 180.0]:
    c, ls = styles[err_deg]
    ax.semilogy(t[:n_show], np.maximum(zeta_traces[err_deg][:n_show], 1e-2),
                color=c, linestyle=ls, linewidth=1.6,
                label=f'{err_deg:.0f}$^\\circ$ initial error')
ax.axhline(2.0, color='k', linestyle=':', linewidth=1.0, alpha=0.6)
ax.text(T_SHOW * 0.985, 2.15, '2$^\\circ$ band', ha='right', fontsize=10)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Angular error (deg)')
ax.set_title('Zeta filter: recovery from 30$^\\circ$/90$^\\circ$/180$^\\circ$'
             ' initial error')
ax.set_xlim(0, T_SHOW)
ax.grid(True, alpha=0.3, which='both')
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig('fig_convergence_multi.pdf', dpi=150, bbox_inches='tight')
plt.savefig('fig_convergence_multi.png', dpi=150, bbox_inches='tight')
print("Saved: fig_convergence_multi.pdf")
