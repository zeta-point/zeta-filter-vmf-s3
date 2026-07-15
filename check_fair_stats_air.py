"""Full test-half statistics (tilt RMSE/median/p95 + heading-rate RMS) for
the fair 2-DOF winning configurations of all four filters — for the report's
headline table."""
import numpy as np
from numpy.linalg import norm
import run as sim
from dynon_data import load_synced

G = 9.80655
ip, dy, _ = load_synced()
t = ip["t_gyr"]; N = len(t)
dts = np.diff(t, prepend=t[0]); dts[0] = np.median(dts[1:])
gyr = ip["gyr"]
acc = np.column_stack([np.interp(t, ip["t_acc"], ip["acc"][:, k])
                       for k in range(3)]) / G
mag_raw = np.column_stack([np.interp(t, ip["t_mag"], ip["mag"][:, k])
                           for k in range(3)])
gs = np.interp(t, ip["t_gps"], ip["gps"][:, 3])
airborne = gs > 8.0
s = mag_raw[airborne]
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
b0 = -np.linalg.solve(Q, u)
lam, V = np.linalg.eigh(Q / (b0 @ Q @ b0 - pc))
A = V @ np.diag(np.sqrt(np.clip(lam, 1e-12, None))) @ V.T
mag = (mag_raw - b0) @ A.T
mag = mag / norm(mag, axis=1, keepdims=True)
acc_n = acc / norm(acc, axis=1, keepdims=True)
g_ref = np.array([0.0, 0.0, 1.0])
cB = float(np.median(np.clip(np.sum(acc_n * mag, axis=1), -1, 1)))
m_ref = np.array([np.sqrt(max(1e-9, 1 - cB*cB)), 0.0, cB])
rate = 1.0 / np.median(dts)
kk = max(3, int(0.5 * rate)); kern = np.ones(kk)/kk
hf = lambda v: v - np.convolve(v, kern, "same")
sg2 = np.mean([np.var(hf(gyr[:, i])) for i in range(3)]) * np.median(dts)

okm = np.isfinite(dy["roll"]) & np.isfinite(dy["pitch"]) & np.isfinite(dy["heading"])
t_dy = dy["t"][okm]
rl = np.radians(dy["roll"][okm]); pt = np.radians(dy["pitch"][okm])
hd = np.radians(dy["heading"][okm])
cg_all = np.column_stack([-np.sin(-pt), np.sin(rl)*np.cos(-pt),
                          np.cos(rl)*np.cos(-pt)])
air_d = np.interp(t_dy, t, airborne.astype(float)) > 0.5
okA = np.isfinite(dy["alt_ft"])
t_alt = dy["t"][okA]; alt_m = dy["alt_ft"][okA] * 0.3048
gs_alt = np.interp(t_alt, ip["t_gps"], ip["gps"][:, 3])
field_elev = np.median(alt_m[gs_alt < 2.0])
agl_dy = np.interp(t_dy, t_alt, alt_m) - field_elev
air_d = air_d & (agl_dy > 15.0)
lo = max(t[0], t_dy[0]) + 60; hi = min(t[-1], t_dy[-1]) - 10
ev = np.where((t_dy > lo) & (t_dy < hi) & air_d)[0]
idx_f = np.clip(np.searchsorted(t, t_dy[ev]), 0, N-1)
half = t_dy[ev] < (t_dy[ev][0] + (t_dy[ev][-1]-t_dy[ev][0])/2)
train = np.where(half)[0]; test = np.where(~half)[0]

hd_un = np.unwrap(hd)
hd_s = np.convolve(hd_un, np.ones(17)/17, "same")
hr_dy = np.gradient(hd_s, t_dy)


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


def run_est(kind, prm):
    qs = np.zeros((N, 4))
    if kind == "zeta":
        sa, smv = prm
        wa2, wm2 = 1/sa**2, 1/smv**2
        f = sim.ZetaFilter(sigma_g_sq=sg2)
        for i in range(N):
            if i > 0:
                f.predict(gyr[i], dts[i])
            qq = sim.quest([acc[i], mag[i]], [g_ref, m_ref], [wa2, wm2])
            f.update(sim.kappa_obs_fisher([acc[i], mag[i]], [wa2, wm2]) * qq)
            qs[i] = f.get_quaternion()
        return qs
    if kind == "mahony":
        f = WeightedMahony(*prm)
    elif kind == "madgwick":
        f = WeightedMadgwick(*prm)
    else:
        f = sim.MEKFFilter(sigma_g_sq=sg2, sigma_a=prm[0], sigma_m=prm[1],
                           sigma_bg_sq=1e-8)
    for i in range(N):
        f.update(gyr[i], acc[i], mag[i], g_ref, m_ref, dts[i])
        qs[i] = f.get_quaternion()
    return qs


def stats(qs):
    b = np.array([sim.quat_rotate(sim.quat_conj(qs[i]), g_ref) for i in idx_f])
    cg = cg_all[ev]
    B = np.zeros((3, 3))
    for j in train[::3]:
        B += np.outer(b[j], cg[j])
    U, _, Vt2 = np.linalg.svd(B)
    Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt2))]) @ Vt2
    e = np.degrees([np.arccos(np.clip(b[j] @ (Rm @ cg[j]), -1, 1))
                    for j in test])
    e = np.asarray(e)
    # heading rate
    psi = np.zeros(N)
    for i in range(N):
        bx = sim.quat_rotate(qs[i], np.array([1.0, 0, 0]))
        psi[i] = np.arctan2(bx[1], bx[0])
    psi = np.unwrap(psi)
    ks = max(3, int(2.0 * rate))
    psi_s = np.convolve(psi, np.ones(ks)/ks, "same")
    hr_f = np.gradient(psi_s, t)
    hrr = min(np.sqrt(np.mean(np.degrees(sg * hr_f[idx_f[test]]
                                         - hr_dy[ev][test])**2))
              for sg in (1, -1))
    return (np.sqrt(np.mean(e**2)), np.median(e), np.percentile(e, 95), hrr)


FAIR = {"zeta": (0.40, 0.07), "mahony": (0.1, 0.2),
        "madgwick": (0.005, 0.2), "mekf": (0.8, 5.0)}
print(f"{'filter':9s} {'config':>14s} {'RMSE':>7s} {'median':>7s} {'p95':>7s} "
      f"{'hdg-rate':>9s}")
for kind, prm in FAIR.items():
    r = stats(run_est(kind, prm))
    print(f"{kind:9s} {str(prm):>14s} {r[0]:7.2f} {r[1]:7.2f} {r[2]:7.2f} "
          f"{r[3]:9.2f}", flush=True)
