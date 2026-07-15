"""Fair two-knob tuning for ALL filters on the Dynon dataset.

Zeta got (sigma_a, sigma_m); level playing field:
  MEKF     : sigma_a x sigma_m directly in its R blocks (the earlier single
             'R scale' could not change the acc:mag trust ratio)
  Mahony   : kp x mag-weight w  (e = 2[(1-w) e_acc + w e_mag], the classical
             weighted vector-error form)
  Madgwick : beta x mag-weight w (weighted Wahba cost; canonical filter has
             beta only — disclosed extension for fairness)

Same protocol: train-half selection (Dynon tilt), test-half score.
Reference: Zeta (sigma_a=0.40, sigma_m=0.07, kappa scale 1.0) = 6.76 deg.
"""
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
k = max(3, int(0.5 * rate)); kern = np.ones(k)/k
hf = lambda v: v - np.convolve(v, kern, "same")
sg2 = np.mean([np.var(hf(gyr[:, i])) for i in range(3)]) * np.median(dts)

okm = np.isfinite(dy["roll"]) & np.isfinite(dy["pitch"])
t_dy = dy["t"][okm]
rl = np.radians(dy["roll"][okm]); pt = np.radians(dy["pitch"][okm])
cg_all = np.column_stack([-np.sin(-pt), np.sin(rl)*np.cos(-pt),
                          np.cos(rl)*np.cos(-pt)])
air_d = np.interp(t_dy, t, airborne.astype(float)) > 0.5
lo = max(t[0], t_dy[0]) + 60; hi = min(t[-1], t_dy[-1]) - 10
ev = np.where((t_dy > lo) & (t_dy < hi) & air_d)[0]
idx_f = np.clip(np.searchsorted(t, t_dy[ev]), 0, N-1)
half = t_dy[ev] < (t_dy[ev][0] + (t_dy[ev][-1]-t_dy[ev][0])/2)
train = np.where(half)[0]; test = np.where(~half)[0]

def dynon_tilt(qs):
    b = np.array([sim.quat_rotate(sim.quat_conj(qs[i]), g_ref) for i in idx_f])
    cg = cg_all[ev]
    B = np.zeros((3, 3))
    for j in train[::3]:
        B += np.outer(b[j], cg[j])
    U, _, Vt2 = np.linalg.svd(B)
    Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt2))]) @ Vt2
    a_tr = np.degrees([np.arccos(np.clip(b[j] @ (Rm @ cg[j]), -1, 1))
                       for j in train])
    a_te = np.degrees([np.arccos(np.clip(b[j] @ (Rm @ cg[j]), -1, 1))
                       for j in test])
    return (np.sqrt(np.mean(np.square(a_tr))),
            np.sqrt(np.mean(np.square(a_te))))


class WeightedMahony(sim.MahonyFilter):
    def __init__(self, kp, w_mag):
        super().__init__(kp=kp, ki=0.0)
        self.w_mag = w_mag

    def update(self, omega, accel, magv, gravity_ref, mag_ref, dt):
        q = self.q
        an = norm(accel); mn = norm(magv)
        if an < 1e-10 or mn < 1e-10:
            wq = np.array([0.0, *omega])
            self.q = sim.quat_normalize(q + 0.5*sim.quat_mult(q, wq)*dt)
            return
        a_b = accel/an; m_b = magv/mn
        v_pred = sim.quat_rotate(sim.quat_conj(q), gravity_ref)
        w_pred = sim.quat_rotate(sim.quat_conj(q), mag_ref)
        e = 2*((1-self.w_mag)*np.cross(a_b, v_pred)
               + self.w_mag*np.cross(m_b, w_pred))
        wc = omega + self.kp*e
        wq = np.array([0.0, *wc])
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


def run_est(make, use_predict=False):
    f = make()
    qs = np.zeros((N, 4))
    for i in range(N):
        f.update(gyr[i], acc[i], mag[i], g_ref, m_ref, dts[i])
        qs[i] = f.get_quaternion()
    return qs


def sweep(label, combos, make):
    best = None
    for prm in combos:
        qs = run_est(lambda: make(*prm))
        tr, te = dynon_tilt(qs)
        print(f"  [{label}] {prm} -> train {tr:.2f} test {te:.2f}", flush=True)
        if best is None or tr < best[0]:
            best = (tr, te, prm)
    print(f"  => {label}: best-by-train {best[2]} -> TEST {best[1]:.2f} deg\n",
          flush=True)
    return best


print("=== fair 2-D sweeps (train-selected, test-scored) ===\n")
import itertools  # noqa: E402
mekf_c = list(itertools.product([0.05, 0.1, 0.2, 0.4], [0.03, 0.07, 0.15, 0.3]))
sweep("mekf(sa,sm)", mekf_c,
      lambda sa, smv: sim.MEKFFilter(sigma_g_sq=sg2, sigma_a=sa, sigma_m=smv,
                                     sigma_bg_sq=1e-8))
mah_c = list(itertools.product([0.1, 0.3, 1.0, 3.0], [0.2, 0.5, 0.8]))
sweep("mahony(kp,wm)", mah_c, lambda kp, w: WeightedMahony(kp, w))
mad_c = list(itertools.product([0.005, 0.015, 0.05, 0.13], [0.2, 0.5, 0.8]))
sweep("madgwick(beta,wm)", mad_c, lambda b, w: WeightedMadgwick(b, w))
print("Zeta reference (sigma_a=0.40, sigma_m=0.07, kappa scale 1): test 6.76 deg")
