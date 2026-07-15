# Flight datasets (not included)

The two **recorded-flight** experiments in the paper are validated on real logs
that are **third-party data and are not redistributed with this repository**.
The synthetic experiments (`run.py`) and the on-target benchmark (`cbench/`)
need nothing from this folder.

To reproduce the flight figures/tables, obtain the logs from the cited works and
place them here (or point the environment variables below at them). Everything in
this folder except this `README.md` is git-ignored, so the data will never be
committed by accident.

## 1. Flying-wing UAV flight — Fig. 8, Table 3

- **Source:** W. Zięba, P. Rzucidło, Ł. Wałek, *Design and Flight Tests of a Small
  Flying Wing UAV*, **Aerospace** 2026, 13(3), 240.
  <https://doi.org/10.3390/aerospace13030240> — **reference [29]** in the paper.
- **Expected location:** `data/uav_flight.mat` (override with `ZETA_UAV_DATA`).
- **Format:** a MATLAB `.mat` file of onboard PRP-W2 recorder CAN channels, each a
  value vector `CAN_<name>` with a matching tick-time vector `CAN_<name>_t`:
  gyroscope `p,q,r`; accelerometer `ax,ay,az`; magnetometer `bx,by,bz`;
  GPS `GPSgs,GPStt,GPSlat,GPSlon,GPSalt`; and `UTC` (used to derive the tick
  rate). `flight_data.load_flight()` resamples these to a common 100 Hz grid,
  resolves gyro/mag axis signs physically, and hard-iron-calibrates the
  magnetometer.
- **Used by:** `run_flight.py`, `plot_flight_agreement_from_cache.py`,
  `analyze_flight_dev.py`.

## 2. MP-02A "Czajka" Dynon + iPhone-13 EFIS flight — Fig. 9/10, Table 4

- **Source:** J. Kaczyński, P. Rzucidło, *A Concept for Smartphone-Based Emergency
  Flight Data Indication Systems in Light Aircraft*, **Sensors** 2026, 26(11),
  3368. <https://doi.org/10.3390/s26113368> — **reference [30]** in the paper.
- **Expected location:** `data/dynon/` (override the folder with `DYNON_DATA_DIR`):
  - `data/dynon/lot_pomiary.mat` — iPhone-13 streams (accelerometer, gyroscope,
    magnetometer, device orientation, GPS) recorded via MATLAB Mobile at ≈16.7 Hz.
  - `data/dynon/Lot_Czajka.mat` — Dynon SkyView D-700 EFIS reference (roll, pitch,
    heading, ground speed, altitude) logged at 8 Hz.
- **Format:** both are MCOS-serialized MATLAB timetables; `dynon_data.py` parses the
  `__function_workspace__` subsystem, time-aligns the two streams by GPS
  ground-speed cross-correlation, and ellipsoid-calibrates the magnetometer.
- **Used by:** `make_dynon_article_figs.py`, `check_fair_2d.py`,
  `check_fair_stats_air.py`, `check_kappa_audit.py`.

## Environment-variable overrides

| Variable | Points to | Default |
|---|---|---|
| `ZETA_UAV_DATA` | the UAV `.mat` file | `data/uav_flight.mat` |
| `DYNON_DATA_DIR` | folder with the two Dynon/iPhone `.mat` files | `data/dynon/` |

If a log is missing, the loaders raise a clear error naming the dataset and its
citation rather than a bare stack trace.
