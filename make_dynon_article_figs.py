"""Article figures for the Dynon-reference flight evaluation (Section 7).

Produces (PDF + PNG, article style):
    fig_dynon_roll.pdf     - aircraft roll: Dynon reference vs the four
                             filters; airborne overview + 5-min zoom
    fig_dynon_tilterr.pdf  - smoothed tilt error vs the Dynon reference,
                             with the train/test split marked

Also prints the test-half tilt statistics (RMSE / median / p95) for the
fair two-parameter configurations, for cross-checking the numbers quoted
in the article text (see check_fair_stats.py).

Charts display strictly airborne samples only (baro altitude > 15 m above
field elevation): taxi and runway segments are excluded both from the
evaluation protocol plots and from display.
"""
import numpy as np
from numpy.linalg import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run as sim
from dynon_data import load_synced

plt.rcParams.update({'font.size': 12, 'lines.linewidth': 1.0})

G = 9.80655
# fair 2-DOF winners (train-half selection; see check_fair_2d.py)
TUNED = {"Zeta": ("zeta", (0.40, 0.07)),
         "Mahony": ("mahony", (0.1, 0.2)),
         "Madgwick": ("madgwick", (0.005, 0.2)),
         "MEKF": ("mekf", (0.8, 5.0))}
COLORS = {"Zeta": "b", "Mahony": "r", "Madgwick": "m", "MEKF": "g",
          "iPhone": "0.45"}


def calibrate_mag_ellipsoid(m, mask):
    s = m[mask]
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    D = np.column_stack([x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z, x, y, z,
                         np.ones_like(x)])
    _, _, Vt = np.linalg.svd(D, full_matrices=False)
    p = Vt[-1]
    Q = np.array([[p[0], p[3], p[4]], [p[3], p[1], p[5]], [p[4], p[5], p[2]]])
    u = p[6:9] / 2
    if np.trace(Q) < 0:
        Q, u, pc = -Q, -u, -p[9]
    else:
        pc = p[9]
    b = -np.linalg.solve(Q, u)
    scale = b @ Q @ b - pc
    lam, V = np.linalg.eigh(Q / scale)
    lam = np.clip(lam, 1e-12, None)
    A = V @ np.diag(np.sqrt(lam)) @ V.T
    return (m - b) @ A.T


ip, dy, _ = load_synced()
t = ip["t_gyr"]; N = len(t)
dts = np.diff(t, prepend=t[0]); dts[0] = np.median(dts[1:])
acc_ph = np.column_stack([np.interp(t, ip["t_acc"], ip["acc"][:, k])
                          for k in range(3)]) / G
mag_ph = np.column_stack([np.interp(t, ip["t_mag"], ip["mag"][:, k])
                          for k in range(3)])
gs = np.interp(t, ip["t_gps"], ip["gps"][:, 3])
airborne = gs > 8.0
m_ell = calibrate_mag_ellipsoid(mag_ph, airborne)
mag = m_ell / norm(m_ell, axis=1, keepdims=True)
acc_n = acc_ph / norm(acc_ph, axis=1, keepdims=True)
rate = 1.0 / np.median(dts)
omega = ip["gyr"].copy()
g_ref = np.array([0.0, 0.0, 1.0])
c = float(np.median(np.clip(np.sum(acc_n * mag, axis=1), -1, 1)))
m_ref = np.array([np.sqrt(max(1e-9, 1 - c*c)), 0.0, c])
k = max(3, int(0.5 * rate)); kern = np.ones(k)/k
hf = lambda x: x - np.convolve(x, kern, "same")
sigma_g2 = np.mean([np.var(hf(omega[:, i])) for i in range(3)]) * np.median(dts)


class WeightedMahony(sim.MahonyFilter):
    def __init__(self, kp, w_mag):
        super().__init__(kp=kp, ki=0.0)
        self.w_mag = w_mag

    def update(self, om, accel, magv, gravity_ref, mag_ref, dt):
        q = self.q
        an = norm(accel); mn = norm(magv)
        if an < 1e-10 or mn < 1e-10:
            wq = np.array([0.0, *om])
            self.q = sim.quat_normalize(q + 0.5*sim.quat_mult(q, wq)*dt)
            return
        a_b = accel/an; m_b = magv/mn
        v_pred = sim.quat_rotate(sim.quat_conj(q), gravity_ref)
        w_pred = sim.quat_rotate(sim.quat_conj(q), mag_ref)
        e = 2*((1-self.w_mag)*np.cross(a_b, v_pred)
               + self.w_mag*np.cross(m_b, w_pred))
        wq = np.array([0.0, *(om + self.kp*e)])
        self.q = sim.quat_normalize(q + 0.5*sim.quat_mult(q, wq)*dt)


class WeightedMadgwick(sim.MadgwickFilter):
    def __init__(self, beta, w_mag):
        super().__init__(beta=beta)
        self.w_mag = w_mag

    def _cost(self, q, accel, magv, gravity_ref, mag_ref):
        q = q/norm(q)
        qi = sim.quat_conj(q)
        g_p = sim.quat_rotate(qi, gravity_ref)
        m_p = sim.quat_rotate(qi, mag_ref)
        a = accel/norm(accel); m = magv/norm(magv)
        return (2*(1-self.w_mag)*norm(g_p-a)**2
                + 2*self.w_mag*norm(m_p-m)**2)


def run_filter(kind, param):
    qs = np.zeros((N, 4))
    if kind == "zeta":
        sa, smv = param
        wa2, wm2 = 1/sa**2, 1/smv**2
        f = sim.ZetaFilter(sigma_g_sq=sigma_g2)
        for i in range(N):
            if i > 0:
                f.predict(omega[i], dts[i])
            qq = sim.quest([acc_ph[i], mag[i]], [g_ref, m_ref], [wa2, wm2])
            kobs = sim.kappa_obs_fisher([acc_ph[i], mag[i]], [wa2, wm2])
            f.update(kobs * qq)
            qs[i] = f.get_quaternion()
            zeta_kappa_trace[i] = f.get_concentration()
            zeta_kobs_trace[i] = kobs
        return qs
    if kind == "mahony":
        f = WeightedMahony(*param)
    elif kind == "madgwick":
        f = WeightedMadgwick(*param)
    else:
        sa, smv = param
        f = sim.MEKFFilter(sigma_g_sq=sigma_g2, sigma_a=sa, sigma_m=smv,
                           sigma_bg_sq=1e-8)
    for i in range(N):
        f.update(omega[i], acc_ph[i], mag[i], g_ref, m_ref, dts[i])
        qs[i] = f.get_quaternion()
    return qs


# Dynon eval grid (roll/pitch instants, airborne, warmup trimmed)
okm = (np.isfinite(dy["roll"]) & np.isfinite(dy["pitch"]))
t_dy = dy["t"][okm]
rl = np.radians(dy["roll"][okm]); pt = np.radians(dy["pitch"][okm])
S_R, S_P = +1, -1
cg = np.column_stack([-np.sin(S_P*pt), np.sin(S_R*rl)*np.cos(S_P*pt),
                      np.cos(S_R*rl)*np.cos(S_P*pt)])
air_d = np.interp(t_dy, t, airborne.astype(float)) > 0.5
lo = max(t[0], t_dy[0]) + 60; hi = min(t[-1], t_dy[-1]) - 10
ev = np.where((t_dy > lo) & (t_dy < hi) & air_d)[0]
idx_f = np.clip(np.searchsorted(t, t_dy[ev]), 0, N-1)
half = t_dy[ev] < (t_dy[ev][0] + (t_dy[ev][-1]-t_dy[ev][0])/2)
train = np.where(half)[0]


def mount_and_angles(b_phone):
    """Mount rotation from the train half (gravity Wahba), then
    aircraft-frame roll/pitch and tilt error on the eval grid."""
    B = np.zeros((3, 3))
    for j in train[::3]:
        B += np.outer(b_phone[j], cg[ev[j]])
    U, _, Vt = np.linalg.svd(B)
    Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    g_est = b_phone @ Rm
    g_est /= norm(g_est, axis=1, keepdims=True)
    roll = np.degrees(np.arctan2(g_est[:, 1], g_est[:, 2])) * S_R
    terr = np.degrees([np.arccos(np.clip(b_phone[j] @ (Rm @ cg[ev[j]]), -1, 1))
                       for j in range(len(ev))])
    return roll, np.asarray(terr)


zeta_kappa_trace = np.zeros(N)
zeta_kobs_trace = np.zeros(N)

angles = {}
for name, (kind, p) in TUNED.items():
    print(f"running {name}...", flush=True)
    qs = run_filter(kind, p)
    b = np.array([sim.quat_rotate(sim.quat_conj(qs[i]), g_ref)
                  for i in idx_f])
    angles[name] = mount_and_angles(b)

# iPhone-own attitude (ceiling: internal ~100 Hz fusion + factory cal)
ptl = np.radians(ip["ori"][:, 1]); rll = np.radians(ip["ori"][:, 2])
b_full = np.column_stack([-np.sin(ptl), np.sin(rll)*np.cos(ptl),
                          np.cos(rll)*np.cos(ptl)])
b_ios = np.column_stack([np.interp(t[idx_f], ip["t_ori"], b_full[:, k])
                         for k in range(3)])
b_ios /= norm(b_ios, axis=1, keepdims=True)
angles["iPhone"] = mount_and_angles(b_ios)

roll_dy = np.degrees(rl[ev])
te = t_dy[ev] - t_dy[ev][0]

# display + statistics mask: strictly airborne (baro agl > 15 m)
okA = np.isfinite(dy["alt_ft"])
t_alt = dy["t"][okA]; alt_m = dy["alt_ft"][okA] * 0.3048
gs_alt = np.interp(t_alt, t, gs)
field_elev = np.median(alt_m[gs_alt < 2.0])
agl_ev = np.interp(t_dy[ev], t_alt, alt_m) - field_elev
vis = agl_ev > 15.0

print("\ntest-half tilt error vs Dynon (gs>8 protocol):")
print(f"{'filter':10s} {'RMSE':>6s} {'median':>7s} {'p95':>6s}")
for name in ["Madgwick", "Zeta", "Mahony", "MEKF", "iPhone"]:
    e = angles[name][1][~half]
    print(f"{name:10s} {np.sqrt(np.mean(e**2)):6.2f} "
          f"{np.median(e):7.2f} {np.percentile(e, 95):6.2f}")

# X7: concentration equilibrium at the 16.7 Hz flight rate -- predicted from
# the estimated sensor noise vs the median concentration the filter reached
dt_med = float(np.median(dts))
kobs_med = float(np.median(zeta_kobs_trace[airborne]))
kappa_eq_pred = np.sqrt(kobs_med / ((2.0 / 3.0) * sigma_g2 * dt_med))
kappa_obs_med = float(np.median(zeta_kappa_trace[airborne]))
print(f"\nEFIS-flight concentration (16.7 Hz): sigma_g2={sigma_g2:.2e}, "
      f"median kappa_obs={kobs_med:.1f}")
print(f"  kappa_eq predicted = {kappa_eq_pred:.0f}, "
      f"observed median ||zeta|| = {kappa_obs_med:.0f} "
      f"({100*abs(kappa_obs_med-kappa_eq_pred)/kappa_eq_pred:.1f}% off)")


def gapplot(ax, tx, y, **kw):
    """Break the line at eval-grid holes (ground segments) instead of
    bridging them; threshold adapts to sample spacing."""
    tx = np.asarray(tx, dtype=float); y = np.asarray(y, dtype=float)
    dt_ = np.diff(tx)
    thr = max(2.0, 3.0 * np.median(dt_))
    br = np.where(dt_ > thr)[0]
    ax.plot(np.insert(tx, br + 1, np.nan), np.insert(y, br + 1, np.nan), **kw)


# ---------- roll: overview + zoom ----------
zoom = (te > 1200) & (te < 1500)
sel_full = np.where(vis)[0][::8]
sel_zoom = np.where(vis & zoom)[0]
fig, axes = plt.subplots(2, 1, figsize=(10, 6.2))
for ax, sel, ttl in [(axes[0], sel_full, "full flight (airborne portion)"),
                     (axes[1], sel_zoom, "5-minute zoom (test half)")]:
    gapplot(ax, te[sel]/60, roll_dy[sel], color="k", lw=1.6,
            label="Dynon reference")
    for name in ["MEKF", "Madgwick", "Mahony", "Zeta"]:
        gapplot(ax, te[sel]/60, angles[name][0][sel], color=COLORS[name],
                lw=0.8, alpha=0.85, label=name)
    ax.set_ylabel("roll (deg)")
    ax.grid(alpha=0.3)
    ax.set_title(ttl, fontsize=12)
axes[0].legend(ncol=5, fontsize=9, loc="lower left")
axes[1].set_xlabel("time (min)")
plt.tight_layout()
plt.savefig("fig_dynon_roll.pdf", dpi=150, bbox_inches="tight")
plt.savefig("fig_dynon_roll.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------- tilt error, smoothed (filters only; iPhone ceiling is kept in
# the console statistics above but not displayed, per revision decision) ----
fig, ax = plt.subplots(figsize=(10, 3.6))
for name in ["Zeta", "Mahony", "Madgwick", "MEKF"]:
    terr = angles[name][1]
    sm = np.convolve(terr, np.ones(80)/80, "same")
    gapplot(ax, te[vis]/60, sm[vis], color=COLORS[name], lw=1.0, label=name)
ax.axvline(te[train[-1]]/60, color="k", ls=":", lw=1)
ax.text(te[train[-1]]/60, ax.get_ylim()[1]*0.66, " train | test", fontsize=9)
ax.set_xlabel("time (min)")
ax.set_ylabel("tilt error (deg)")
ax.grid(alpha=0.3)
ax.legend(ncol=4, fontsize=9)
plt.tight_layout()
plt.savefig("fig_dynon_tilterr.pdf", dpi=150, bbox_inches="tight")
plt.savefig("fig_dynon_tilterr.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved: fig_dynon_roll.pdf/.png, fig_dynon_tilterr.pdf/.png")
