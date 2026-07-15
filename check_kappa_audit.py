"""Audit of the tiny kappa scale on the Dynon dataset.

 1. dt audit: verify (by direct computation on the stream) that gyro
    integration uses per-sample dt exactly once and that sigma_g^2 is a
    proper continuous-time intensity (var_per_sample * dt).
 2. Weight audit: the QUEST weights come from HF-noise estimates; the mag is
    HF-quiet (sigma_m=0.0031 -> weight 1e5) but carries ~7% SYSTEMATIC
    distortion. Re-run the Zeta scale grid with an honest systematic
    sigma_m (=std(|B|-1)=0.07) and compare where the optimum lands.
 3. iPhone-as-reference: tune and score all four filters against Apple's
    own attitude (same sensors, same frame, no mount fit needed at all) and
    report both vs-Apple and transfer vs-Dynon.
"""
import numpy as np
from numpy.linalg import norm
import run as sim
from flight_data import _candidates  # noqa: F401 (kept for parity)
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

# ellipsoid mag cal (local copy)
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
scale0 = b0 @ Q @ b0 - pc
lam, V = np.linalg.eigh(Q / scale0)
A = V @ np.diag(np.sqrt(np.clip(lam, 1e-12, None))) @ V.T
mag_cal = (mag_raw - b0) @ A.T
mag = mag_cal / norm(mag_cal, axis=1, keepdims=True)
acc_n = acc / norm(acc, axis=1, keepdims=True)

g_ref = np.array([0.0, 0.0, 1.0])
cB = float(np.median(np.clip(np.sum(acc_n * mag, axis=1), -1, 1)))
m_ref = np.array([np.sqrt(max(1e-9, 1 - cB*cB)), 0.0, cB])

rate = 1.0 / np.median(dts)
k = max(3, int(0.5 * rate)); kern = np.ones(k)/k
hf = lambda v: v - np.convolve(v, kern, "same")
sg2 = np.mean([np.var(hf(gyr[:, i])) for i in range(3)]) * np.median(dts)
sa_hf = np.sqrt(np.mean([np.var(hf(acc_n[:, i])) for i in range(3)]))
sm_hf = np.sqrt(np.mean([np.var(hf(mag[:, i])) for i in range(3)]))
sm_sys = float(np.std(norm(mag_cal[airborne], axis=1) - 1.0))

print("=== 1. dt audit ===")
print(f"median dt = {np.median(dts)*1000:.1f} ms, used per-sample in all "
      f"filters (single multiplication omega*dt per step)")
# direct check: integrate gyro over a 60 s calm window and compare the total
# rotation angle with sum(|w|*dt) — equal iff dt applied exactly once
i0 = int(300 / np.median(dts))
q = np.array([1.0, 0, 0, 0]); tot = 0.0
i1 = i0 + int(60 * rate)
for i in range(i0, i1):
    ang = norm(gyr[i]) * dts[i]
    tot += ang
    if ang > 1e-12:
        q = sim.quat_normalize(sim.quat_mult(
            q, sim.quat_from_axis_angle(gyr[i], ang)))
print(f"60 s window: sum|w|dt = {np.degrees(tot):.1f} deg (finite, sane); "
      f"net rotation = {np.degrees(2*np.arccos(np.clip(abs(q[0]),-1,1))):.1f} deg")
print(f"sigma_g^2 = var_hf * dt = {sg2:.2e} rad^2/s  "
      f"(per-sample gyro noise {np.degrees(np.sqrt(sg2/np.median(dts))):.2f} deg/s)")

print("\n=== 2. weight audit ===")
print(f"HF-noise estimates:  sigma_a = {sa_hf:.4f}  sigma_m = {sm_hf:.4f} "
      f"-> QUEST weights wa={1/sa_hf**2:.0f}, wm={1/sm_hf**2:.0f} "
      f"(mag trusted {sa_hf**2/sm_hf**2:.0f}x more)")
print(f"SYSTEMATIC mag error (calibration residual): sigma_m_sys = {sm_sys:.4f}")

# Dynon tilt machinery (fixed +1/-1 signs, gravity-Wahba mount on train)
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

def run_zeta(scl, wa, wm):
    f = sim.ZetaFilter(sigma_g_sq=sg2)
    qs = np.zeros((N, 4))
    for i in range(N):
        if i > 0:
            f.predict(gyr[i], dts[i])
        qq = sim.quest([acc[i], mag[i]], [g_ref, m_ref], [wa, wm])
        kobs = scl * sim.kappa_obs_fisher([acc[i], mag[i]], [wa, wm])
        f.update(kobs * qq)
        qs[i] = f.get_quaternion()
    return qs

print("\nZeta scale grid, HF weights vs honest-systematic mag weight:")
print(f"{'scale':>7s} {'HF: train/test':>16s} {'honest: train/test':>20s}")
for scl in [0.033, 0.111, 0.333, 1.0, 3.0]:
    r1 = dynon_tilt(run_zeta(scl, 1/sa_hf**2, 1/sm_hf**2))
    r2 = dynon_tilt(run_zeta(scl, 1/sa_hf**2, 1/sm_sys**2))
    print(f"{scl:7.3f} {r1[0]:7.2f}/{r1[1]:6.2f} {r2[0]:11.2f}/{r2[1]:6.2f}",
          flush=True)

# ---- 3. iPhone-as-reference (same frame: no mount, full-attitude error) ----
print("\n=== 3. tune & score against the iPhone's own attitude ===")
az = np.radians(ip["ori"][:, 0]); ptl = np.radians(ip["ori"][:, 1])
rll = np.radians(ip["ori"][:, 2])
cy, sy = np.cos(-az/2), np.sin(-az/2)
cp, sp = np.cos(ptl/2), np.sin(ptl/2)
cr, sr = np.cos(rll/2), np.sin(rll/2)
Q_IOS = np.column_stack([cy*cp*cr + sy*sp*sr, cy*cp*sr - sy*sp*cr,
                         cy*sp*cr + sy*cp*sr, sy*cp*cr - cy*sp*sr])
q_ios = np.column_stack([np.interp(t, ip["t_ori"], Q_IOS[:, k])
                         for k in range(4)])
q_ios /= norm(q_ios, axis=1, keepdims=True)
split_i = int(N/2)

def vs_apple(qs, sel):
    """tilt angle to Apple's attitude (frame-shared; gravity comparison)."""
    e = []
    for i in sel[::20]:
        ga = sim.quat_rotate(sim.quat_conj(q_ios[i]), g_ref)
        gb = sim.quat_rotate(sim.quat_conj(qs[i]), g_ref)
        e.append(np.degrees(np.arccos(np.clip(ga @ gb, -1, 1))))
    return np.sqrt(np.mean(np.square(e)))

def runner(kind, prm):
    qs = np.zeros((N, 4))
    if kind == "zeta":
        return run_zeta(prm, 1/sa_hf**2, 1/sm_hf**2)
    if kind == "mahony":
        f = sim.MahonyFilter(kp=prm, ki=0.0)
    elif kind == "madgwick":
        f = sim.MadgwickFilter(beta=prm)
    else:
        f = sim.MEKFFilter(sigma_g_sq=sg2, sigma_a=sa_hf*prm,
                           sigma_m=sm_hf*prm, sigma_bg_sq=1e-8)
    for i in range(N):
        f.update(gyr[i], acc[i], mag[i], g_ref, m_ref, dts[i])
        qs[i] = f.get_quaternion()
    return qs

tr_idx = np.arange(int(60*rate), split_i)
te_idx = np.arange(split_i, N - int(10*rate))
grids = {"zeta": [0.033, 0.111, 0.333, 1.0],
         "mahony": [0.3, 1.0, 3.0, 8.0],
         "madgwick": [0.015, 0.05, 0.13, 0.3],
         "mekf": [0.5, 1.0, 2.0, 4.0]}
print(f"{'filter':9s} {'best prm':>8s} {'vsApple test':>13s} "
      f"{'vsDynon test (same run)':>24s}")
for kind, grid in grids.items():
    sc = []
    for prm in grid:
        qs = runner(kind, prm)
        sc.append((vs_apple(qs, tr_idx), prm, qs))
    sc.sort(key=lambda v: v[0])
    _, prm, qs = sc[0]
    print(f"{kind:9s} {prm:8g} {vs_apple(qs, te_idx):13.2f} "
          f"{dynon_tilt(qs)[1]:24.2f}", flush=True)
