"""Extract the Dynon+iPhone13 dataset from the MCOS-serialized .mat files.

Parses the __function_workspace__ subsystem (scipy internals) and maps the
known payload arrays into a clean structure:

  iphone: t (s, common origin), acc (m/s^2, phone axes), gyr (rad/s),
          mag (uT), orient (deg: azimuth, pitch, roll), gps
  dynon:  t (s, same origin), roll, pitch, heading (deg),
          gs (knots), alt_ft, t_abs_ms

Both streams carry absolute POSIX-ms timestamps, so synchronization is
established from the data (and cross-checked against GPS speed), not
assumed. Run as a script for a sync/rate report.
"""
import io
import os

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader

# Raw Dynon+iPhone13 .mat files (lot_pomiary.mat, Lot_Czajka.mat). These are
# third-party data and are NOT redistributed with this repository (ref [30]).
# Default location is data/dynon/ under the repo root; override with the
# DYNON_DATA_DIR environment variable. See data/README.md.
BASE = os.environ.get(
    "DYNON_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dynon"))

_MISSING_MSG = (
    "\nDynon+iPhone flight log not found at:\n    {path}\n\n"
    "This dataset is third-party and is NOT redistributed with this repository.\n"
    "It is the MP-02A \"Czajka\" EFIS flight of J. Kaczynski and P. Rzucidlo,\n"
    "\"A Concept for Smartphone-Based Emergency Flight Data Indication Systems in\n"
    "Light Aircraft,\" Sensors 2026, 26(11), 3368, https://doi.org/10.3390/s26113368\n"
    "(reference [30] in the paper). Place lot_pomiary.mat and Lot_Czajka.mat in\n"
    "data/dynon/, or set the DYNON_DATA_DIR environment variable to their folder.\n"
    "See data/README.md for the expected format.\n"
)


def _require(path):
    """Return path if the data file exists, else raise a clear citation error."""
    if not os.path.exists(path):
        raise FileNotFoundError(_MISSING_MSG.format(path=path))
    return path


def _subsystem(path):
    d = loadmat(_require(path), variable_names=["__function_workspace__"])
    ss = io.BytesIO(d["__function_workspace__"].tobytes())
    ss.seek(8)
    mr = MatFile5Reader(ss, byte_order="<")
    mr.initialize_read()
    hdr, _ = mr.read_var_header()
    return mr.read_var_array(hdr)


def _mcos_cells(blob):
    x = np.atleast_1d(blob["MCOS"]).flat[0]
    x = np.atleast_1d(x["arr"])
    while x.dtype == object and x.size == 1:
        x = np.atleast_1d(x.flat[0])
    return x.ravel()


def _col(x):
    return np.asarray(x).ravel().astype(np.float64)


def load_iphone():
    arr = _mcos_cells(_subsystem(f"{BASE}/lot_pomiary.mat"))

    def _unwrap_obj(x):
        x = np.atleast_1d(x)
        while x.dtype == object and x.size == 1:
            x = np.atleast_1d(x.flat[0])
        return x

    def tt(i_time, i_data, ncol):
        t_ms = np.real(_col(arr[i_time]))
        d = np.atleast_1d(arr[i_data]).flat[0]
        cols_raw = _unwrap_obj(d["data"]).ravel()
        cols = [_col(_unwrap_obj(cols_raw[k])) for k in range(ncol)]
        return t_ms, np.column_stack(cols)

    t_acc, acc = tt(2, 4, 3)     # m/s^2, phone axes X,Y,Z
    t_mag, mag = tt(5, 7, 3)     # uT
    t_ori, ori = tt(8, 10, 3)    # deg: azimuth, pitch, roll
    t_gyr, gyr = tt(11, 13, 3)   # rad/s
    t_gps, gps = tt(14, 16, 6)   # lat, lon, alt, speed, course, accuracy
    return {"t_acc": t_acc, "acc": acc, "t_mag": t_mag, "mag": mag,
            "t_ori": t_ori, "ori": ori, "t_gyr": t_gyr, "gyr": gyr,
            "t_gps": t_gps, "gps": gps}


def load_dynon():
    arr = _mcos_cells(_subsystem(f"{BASE}/Lot_Czajka.mat"))
    cells = np.atleast_1d(arr[36]).ravel()
    session_t = _col(cells[0])
    t_abs_ms = np.real(_col(arr[2]))       # datetime column; may contain NaN
    # absolute ms at session_t = 0, from the valid datetime rows
    off = np.nanmedian(t_abs_ms - session_t * 1000.0)
    out = {
        "session_t": session_t,
        "lat": _col(cells[4]), "lon": _col(cells[5]),
        "alt_ft": _col(cells[6]), "gs_kn": _col(cells[7]),
        "course": _col(cells[8]),
        "pitch": _col(cells[15]), "roll": _col(cells[16]),
        "heading": _col(cells[17]),
        "t_abs_ms": off + session_t * 1000.0,
    }
    return out


def load_synced(fine_sync=True):
    """Common time base (s). Handles whole-hour clock offsets between the
    Dynon datetime and the iPhone clock (timezone/DST), then refines the
    residual offset by cross-correlating GPS ground speed."""
    ip = load_iphone()
    dy = load_dynon()
    t0 = ip["t_gyr"][0]
    for k in list(ip.keys()):
        if k.startswith("t_"):
            ip[k] = (ip[k] - t0) / 1000.0
    t_dy = (dy["t_abs_ms"] - t0) / 1000.0

    # coarse: whole-hour shift maximizing overlap with the iphone span
    spans = []
    for h in range(-3, 4):
        lo = max(0.0, t_dy[0] + 3600 * h)
        hi = min(ip["t_gyr"][-1], t_dy[-1] + 3600 * h)
        spans.append((hi - lo, h))
    _, h = max(spans)
    t_dy = t_dy + 3600 * h
    dy["hour_shift"] = h

    # fine: GPS ground-speed cross-correlation (0.5 s grid, +-120 s)
    lag = 0.0
    if fine_sync:
        ok = np.isfinite(dy["gs_kn"])
        lo = max(ip["t_gps"][0], t_dy[ok][0])
        hi = min(ip["t_gps"][-1], t_dy[ok][-1])
        tt = np.arange(lo, hi, 0.5)
        v_ip = np.interp(tt, ip["t_gps"], ip["gps"][:, 3])
        best = (-2.0, 0.0)
        for lg in np.arange(-120, 120.5, 0.5):
            v_dy = np.interp(tt, t_dy[ok] + lg, dy["gs_kn"][ok] * 0.514444)
            c = np.corrcoef(v_ip, v_dy)[0, 1]
            if c > best[0]:
                best = (c, lg)
        lag = best[1]
        dy["sync_corr"] = best[0]
    dy["t"] = t_dy + lag
    dy["fine_lag"] = lag
    return ip, dy, t0


if __name__ == "__main__":
    ip, dy, t0 = load_synced()
    print("=== rates and spans (s, common origin) ===")
    for k in ["t_acc", "t_gyr", "t_mag", "t_ori", "t_gps"]:
        t = ip[k]
        print(f"  iphone {k[2:]:5s}: {t[0]:8.1f} .. {t[-1]:8.1f}  "
              f"n={len(t):6d}  rate={ (len(t)-1)/(t[-1]-t[0]):6.2f} Hz  "
              f"dt median {np.median(np.diff(t))*1000:6.1f} ms  "
              f"max {np.max(np.diff(t))*1000:7.1f} ms")
    t = dy["t"]
    print(f"  dynon        : {t[0]:8.1f} .. {t[-1]:8.1f}  n={len(t):6d}  "
          f"rate={(len(t)-1)/(t[-1]-t[0]):6.2f} Hz  "
          f"dt median {np.median(np.diff(t))*1000:6.1f} ms")

    print("\n=== synchronization ===")
    print(f"  hour shift applied : {dy['hour_shift']:+d} h")
    print(f"  fine lag from GPS  : {dy['fine_lag']:+.1f} s (corr {dy.get('sync_corr', float('nan')):.4f})")
    ok = np.isfinite(dy["gs_kn"])
    lo = max(ip["t_gps"][0], dy["t"][ok][0])
    hi = min(ip["t_gps"][-1], dy["t"][ok][-1])
    tt = np.arange(lo, hi, 1.0)
    v_ip = np.interp(tt, ip["t_gps"], ip["gps"][:, 3])
    v_dy = np.interp(tt, dy["t"][ok], dy["gs_kn"][ok] * 0.514444)
    print(f"  overlap {hi-lo:.0f} s; synced speed agreement RMS "
          f"{np.sqrt(np.mean((v_ip-v_dy)**2)):.2f} m/s")

    print("\n=== flight character (Dynon) ===")
    print(f"  roll  {np.nanmin(dy['roll']):+.1f}..{np.nanmax(dy['roll']):+.1f} deg, "
          f"pitch {np.nanmin(dy['pitch']):+.1f}..{np.nanmax(dy['pitch']):+.1f} deg")
    for k in ["roll", "pitch", "heading", "gs_kn"]:
        nan = np.isnan(dy[k]).mean() * 100
        print(f"  {k:8s}: {nan:5.1f}% NaN")
    gs = dy["gs_kn"] * 0.514444
    rate = (len(t) - 1) / (t[-1] - t[0])
    print(f"  ground speed mean (moving) {np.nanmean(gs[gs>4]):.1f} m/s, "
          f"airborne ~{np.nansum(gs>8)/rate:.0f} s")
