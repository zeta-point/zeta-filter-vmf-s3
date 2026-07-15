"""Loader and preprocessing for the recorded UAV flight (data/uav_flight.mat).

The flight log itself is third-party data and is NOT redistributed with this
repository; see data/README.md for how to obtain it (ref [29] in the paper).

Handles:
  - UTC-derived timebase (the raw tick rate is ~38.36 kticks/s, NOT 50 k)
  - resampling gyro/acc/mag onto a common 100 Hz frame grid
  - gyro axis mapping/sign resolution — done physically and independent of
    the magnetometer: a world-fixed direction observed in the body frame
    evolves as v_dot = -omega x v, so the correct mapping minimizes one-step
    prediction error of the measured gravity direction. (The two MATLAB
    decoder versions swap p/q on CAN IDs 303/304, so this cannot be trusted
    from the decoder alone.)
  - magnetometer hard-iron (sphere) calibration on in-flight samples, then
    the same one-step test to resolve the mag axis signs relative to the
    gyro/accel frame
  - reference vectors: gravity up + magnetic field with inclination taken
    from the data (heading is relative to magnetic north)

Run as a script for diagnostics; import load_flight() for filter runs.
"""
import itertools
import os

import numpy as np
from numpy.linalg import norm
from scipy.io import loadmat

# The UAV flight log is not shipped with the repository (third-party data,
# ref [29]). Default location is data/uav_flight.mat under the repo root;
# override with the ZETA_UAV_DATA environment variable. See data/README.md.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.environ.get(
    "ZETA_UAV_DATA", os.path.join(_REPO_ROOT, "data", "uav_flight.mat"))

_MISSING_MSG = (
    "\nUAV flight log not found at:\n    {path}\n\n"
    "This dataset is third-party and is NOT redistributed with this repository.\n"
    "It is the flying-wing UAV flight of W. Zieba, P. Rzucidlo and L. Walek,\n"
    "\"Design and Flight Tests of a Small Flying Wing UAV,\" Aerospace 2026, 13(3),\n"
    "240, https://doi.org/10.3390/aerospace13030240 (reference [29] in the paper).\n"
    "Place the log at data/uav_flight.mat, or set the ZETA_UAV_DATA environment\n"
    "variable to its path. See data/README.md for the expected format.\n"
)


def _require(path):
    """Return path if the data file exists, else raise a clear citation error."""
    if not os.path.exists(path):
        raise FileNotFoundError(_MISSING_MSG.format(path=path))
    return path


def _timebase(d):
    """ticks per second from the GPS UTC seconds channel."""
    utc = d["CAN_UTC"].astype(np.int64)
    utc_t = d["CAN_UTC_t"].astype(np.int64)
    return (utc_t[-1] - utc_t[0]) / (utc[-1] - utc[0])


def load_raw(path=DEFAULT_PATH):
    d = loadmat(_require(path), squeeze_me=True)
    tps = _timebase(d)
    ch = {}
    for name in ["p", "q", "r", "ax", "ay", "az", "bx", "by", "bz"]:
        ch[name] = (d[f"CAN_{name}_t"].astype(np.float64) / tps,
                    d[f"CAN_{name}"].astype(np.float64))
    gps = {
        "t": d["CAN_GPSgs_t"].astype(np.float64) / tps,
        "gs": d["CAN_GPSgs"].astype(np.float64),
        "tt": d["CAN_GPStt"].astype(np.float64),
        "lat": d["CAN_GPSlat"].astype(np.float64),
        "lon": d["CAN_GPSlon"].astype(np.float64),
        "alt": d["CAN_GPSalt"].astype(np.float64),
    }
    return ch, gps, tps


def frame_grid(ch, rate=100.0):
    t0 = max(ch[k][0][0] for k in ch)
    t1 = min(ch[k][0][-1] for k in ch)
    n = int((t1 - t0) * rate)
    return t0 + np.arange(n) / rate


def calibrate_mag_sphere(m, mask=None):
    """Hard-iron sphere fit ||m - b|| = R (linear least squares).

    Much better conditioned than a full ellipsoid fit when attitude coverage
    is limited to normal flight envelopes. Returns unit-field vectors, b, R.
    """
    s = m[mask] if mask is not None else m
    D = np.column_stack([2 * s, np.ones(len(s))])
    y = np.sum(s * s, axis=1)
    sol, *_ = np.linalg.lstsq(D, y, rcond=None)
    b = sol[:3]
    R = np.sqrt(sol[3] + b @ b)
    return (m - b) / R, b, R


def _propagate(omega, dt, sl):
    """Quaternion trajectory over the window from gyro only (q0 = identity)."""
    import run as sim
    n = sl.stop - sl.start
    qs = np.zeros((n, 4))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    qs[0] = q
    for j in range(1, n):
        w = omega[sl.start + j - 1]
        ang = norm(w) * dt
        if ang > 1e-12:
            dq = sim.quat_from_axis_angle(w, ang)
            q = sim.quat_normalize(sim.quat_mult(q, dq))
        qs[j] = q
    return qs


def window_score(qs, v, sl, H):
    """Windowed relative-rotation consistency score.

    For windows of H steps, the gyro-integrated relative rotation
    q_rel = q_{t0}^-1 (x) q_{t1} predicts the world-fixed body direction as
    v(t1) = R(q_rel)^T v(t0). Returns mean squared prediction error.
    """
    import run as sim
    n = len(qs)
    err, cnt = 0.0, 0
    for j0 in range(0, n - H, H // 2):
        j1 = j0 + H
        q_rel = sim.quat_mult(sim.quat_conj(qs[j0]), qs[j1])
        v_pred = sim.quat_rotate(sim.quat_conj(q_rel), v[sl.start + j0])
        err += np.sum((v_pred - v[sl.start + j1]) ** 2)
        cnt += 1
    return err / cnt


def _dynamic_window(gyr, rate, seconds=60):
    e = np.convolve(np.sum(gyr ** 2, axis=1), np.ones(int(seconds * rate)),
                    "same")
    i0 = max(0, int(np.argmax(e) - seconds / 2 * rate))
    return slice(i0, i0 + int(seconds * rate))


def _candidates(x, tag_a, tag_b):
    """16 axis hypotheses: optional first/second column swap x sign flips."""
    out = {}
    for swap in [False, True]:
        base = x[:, [1, 0, 2]] if swap else x
        for signs in itertools.product([1, -1], repeat=3):
            out[(tag_b if swap else tag_a) + str(signs)] = base * np.array(signs)
    return out


def resolve_axes(gyr_pqr, acc_n, mag_n, dt, rate):
    """Joint gyro x mag axis resolution.

    Primary score: magnetometer windowed consistency (clean channel, immune
    to kinematic acceleration). Tie-break/confirmation: low-passed gravity
    direction. H = 0.5 s windows give degree-scale rotations, well above
    the sensor noise floor.
    """
    sl = _dynamic_window(gyr_pqr, rate)
    H = int(0.5 * rate)

    # low-pass accel direction for the confirmation score (kills vibration)
    k = int(0.3 * rate)
    kern = np.ones(k) / k
    acc_f = np.column_stack([np.convolve(acc_n[:, i], kern, "same")
                             for i in range(3)])
    acc_f /= norm(acc_f, axis=1, keepdims=True)

    results = []
    for glab, omega in _candidates(gyr_pqr, "pqr", "qpr").items():
        qs = _propagate(omega, dt, sl)
        best_mlab, best_msc = None, np.inf
        for mlab, m in _candidates(mag_n, "xyz", "yxz").items():
            mm = m / norm(m, axis=1, keepdims=True)
            sc = window_score(qs, mm, sl, H)
            if sc < best_msc:
                best_mlab, best_msc = mlab, sc
        asc = window_score(qs, acc_f, sl, H)
        results.append((best_msc, asc, glab, best_mlab))
    results.sort()
    return results, sl


def absolute_frame_score(omega, acc, mag, g_ref, m_ref, dt, skip_s=30.0):
    """Decisive discriminator among relative-rotation-equivalent candidates.

    Candidates whose gyro+mag frames are consistently rotated by 180 deg
    relative to the accelerometer frame are invisible to windowed relative
    tests, but tear an absolute attitude filter apart: the fused attitude
    then mispredicts gravity persistently. Runs a Mahony filter and returns
    the mean squared gravity innovation after an initial transient.
    """
    import run as sim
    filt = sim.MahonyFilter(kp=1.0, ki=0.0)
    n = len(omega)
    skip = int(skip_s / dt)
    err, cnt = 0.0, 0
    for i in range(n):
        filt.update(omega[i], acc[i], mag[i], g_ref, m_ref, dt)
        if i >= skip:
            a_pred = sim.quat_rotate(sim.quat_conj(filt.q), g_ref)
            an = acc[i] / norm(acc[i])
            err += np.sum((an - a_pred) ** 2)
            cnt += 1
    return err / cnt


def load_flight(path=DEFAULT_PATH, rate=100.0):
    """Full pipeline. Returns dict with t, dt, omega (rad/s), acc (g),
    mag (unit field), g_ref, m_ref, gps, diag."""
    ch, gps, tps = load_raw(path)
    t = frame_grid(ch, rate)
    dt = 1.0 / rate

    def col(name):
        ts, xs = ch[name]
        return np.interp(t, ts, xs)

    p, q, r = col("p"), col("q"), col("r")
    acc = np.column_stack([col("ax"), col("ay"), col("az")])
    mag_raw = np.column_stack([col("bx"), col("by"), col("bz")])

    # in-flight mask from GPS ground speed (> 8 m/s), for mag calibration
    gs = np.interp(t, gps["t"], gps["gs"])
    inflight = gs > 8.0

    d2r = np.pi / 180.0
    gyr_pqr = np.column_stack([p, q, r]) * d2r
    acc_n = acc / norm(acc, axis=1, keepdims=True)

    mag_sphere, b_hi, R_hi = calibrate_mag_sphere(mag_raw, inflight)
    mag_n = mag_sphere / norm(mag_sphere, axis=1, keepdims=True)

    results, sl = resolve_axes(gyr_pqr, acc_n, mag_n, dt, rate)

    # Discriminate the mag-score-tied candidates (180 deg frame rotations)
    # by absolute-frame consistency on a decimated stream (Mahony innovation).
    g_ref = np.array([0.0, 0.0, 1.0])
    tie_tol = 1.2 * results[0][0]
    tied = [rr for rr in results if rr[0] <= tie_tol]
    dec = slice(0, len(t), 4)  # 25 Hz is plenty for this test
    abs_scores = []
    for msc, asc, glab, mlab in tied:
        om = _candidates(gyr_pqr, "pqr", "qpr")[glab][dec]
        mg = _candidates(mag_n, "xyz", "yxz")[mlab][dec]
        mg = mg / norm(mg, axis=1, keepdims=True)
        an_d = acc_n[dec]
        cc = float(np.median(np.clip(np.sum(an_d * mg, axis=1), -1, 1)))
        mr = np.array([np.sqrt(max(1e-9, 1 - cc * cc)), 0.0, cc])
        sc = absolute_frame_score(om, an_d, mg, g_ref, mr, 4.0 / rate)
        abs_scores.append((sc, glab, mlab))
    abs_scores.sort()
    _, gyro_label, mag_label = abs_scores[0]

    omega = _candidates(gyr_pqr, "pqr", "qpr")[gyro_label]
    mag = _candidates(mag_n, "xyz", "yxz")[mag_label]
    mag = mag / norm(mag, axis=1, keepdims=True)

    # references: body z up (az ~ +1 g when level)
    g_ref = np.array([0.0, 0.0, 1.0])
    an = acc_n
    mn = mag / norm(mag, axis=1, keepdims=True)
    c = float(np.median(np.clip(np.sum(an * mn, axis=1), -1, 1)))
    m_ref = np.array([np.sqrt(max(1e-9, 1 - c * c)), 0.0, c])

    return {
        "t": t - t[0], "dt": dt, "omega": omega, "acc": acc, "mag": mn,
        "g_ref": g_ref, "m_ref": m_ref, "gps": gps, "inflight": inflight,
        "dyn_window": (t[sl.start] - t[0], t[sl.stop - 1] - t[0]),
        "diag": {
            "ticks_per_s": tps,
            "gyro_mapping": gyro_label, "mag_mapping": mag_label,
            "abs_scores": [(f"{g} | {m}", round(sc, 4))
                           for sc, g, m in abs_scores],
            "ranking_top4": [(f"{g} | {m}", round(ms, 6), round(asc, 6))
                             for ms, asc, g, m in results[:4]],
            "mag_offset_uT": b_hi, "mag_radius_uT": R_hi,
            "mag_norm_std_after": float(np.std(norm(mag_sphere, axis=1))),
            "cos_g_B": c,
        },
    }


if __name__ == "__main__":
    f = load_flight()
    d = f["diag"]
    print(f"ticks/s          : {d['ticks_per_s']:.1f}")
    print(f"frames           : {len(f['t'])} @ {1/f['dt']:.0f} Hz ({f['t'][-1]:.1f} s)")
    print(f"dynamic window   : {f['dyn_window'][0]:.0f}-{f['dyn_window'][1]:.0f} s")
    print(f"gyro mapping     : {d['gyro_mapping']}   mag mapping: {d['mag_mapping']}")
    print("relative ranking :")
    for row in d['ranking_top4']:
        print(f"   {row}")
    print("absolute scores  :")
    for row in d['abs_scores']:
        print(f"   {row}")
    print(f"mag offset       : {d['mag_offset_uT']} uT, radius {d['mag_radius_uT']:.1f} uT")
    print(f"mag |B| cal std  : {d['mag_norm_std_after']:.4f} (unit)")
    print(f"cos(g,B)         : {d['cos_g_B']:.3f} "
          f"(angle {np.degrees(np.arccos(d['cos_g_B'])):.1f} deg)")
    print(f"accel |a| median : {np.median(norm(f['acc'], axis=1)):.4f} g")
