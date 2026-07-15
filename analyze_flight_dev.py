"""Decompose filter-vs-MEKF deviation on the flight into tilt vs heading,
and correlate with flight dynamics (turn rate, accel magnitude anomaly)."""
import numpy as np
from numpy.linalg import norm
import run as sim
from flight_data import load_flight

d = np.load("cache_flight.npz")
t = d["t"]; q_z = d["q_z"]; q_m = d["q_m"]; q_d = d["q_d"]; q_k = d["q_k"]

f = load_flight()
acc, omega = f["acc"], f["omega"]
g_ref = f["g_ref"]

N = len(t)
skip = int(30 / (t[1] - t[0]))


def gravity_body(qs, i):
    return sim.quat_rotate(sim.quat_conj(qs[i]), g_ref)


names = [("Zeta", q_z), ("Mahony", q_m), ("Madgwick", q_d)]
tilt = {n: np.zeros(N) for n, _ in names}
full = {n: np.zeros(N) for n, _ in names}

for i in range(N):
    gk = gravity_body(q_k, i)
    for n, qs in names:
        gf = gravity_body(qs, i)
        tilt[n][i] = np.degrees(np.arccos(np.clip(gf @ gk, -1, 1)))
        full[n][i] = np.degrees(sim.quat_error_angle(q_k[i], qs[i]))

print("deviation from MEKF after 30 s (RMS):")
print(f"{'filter':10s} {'full':>8s} {'tilt':>8s} {'~heading':>9s}")
for n, _ in names:
    fr = np.sqrt(np.mean(full[n][skip:] ** 2))
    tr = np.sqrt(np.mean(tilt[n][skip:] ** 2))
    print(f"{n:10s} {fr:8.2f} {tr:8.2f} {np.sqrt(max(fr**2 - tr**2, 0)):9.2f}")

# where do deviations happen? correlate with turn rate and accel anomaly
r_abs = np.abs(np.degrees(omega[:, 2]))
a_anom = np.abs(norm(acc, axis=1) - np.median(norm(acc, axis=1)))
zdev = full["Zeta"]
print("\ncorrelation of Zeta-MEKF deviation with |r| (turn rate): "
      f"{np.corrcoef(zdev[skip:], r_abs[skip:])[0,1]:.3f}")
print("correlation with | |a|-1g | (accel anomaly):             "
      f"{np.corrcoef(zdev[skip:], a_anom[skip:])[0,1]:.3f}")

# pairwise agreement among the three lightweight filters
print("\npairwise lightweight agreement (RMS deg):")
pairs = [("Zeta", q_z, "Mahony", q_m), ("Zeta", q_z, "Madgwick", q_d),
         ("Mahony", q_m, "Madgwick", q_d)]
for na, qa, nb, qb in pairs:
    dv = np.array([sim.quat_error_angle(qa[i], qb[i]) for i in range(skip, N)])
    print(f"  {na}-{nb}: {np.degrees(np.sqrt(np.mean(dv**2))):.2f}")
