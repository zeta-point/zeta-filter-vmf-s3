"""Replot fig_iso_noise_sweep at 3:2 aspect from cached data.

Reads cache_isotropic.npz and emits the isotropic-noise
gyroscope-sensitivity plot (RMSE vs sigma_g^2) at 3:2 aspect ratio:

    fig_iso_noise_sweep_3x2.png/pdf

No simulation is re-run.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

CACHE = "cache_isotropic.npz"
FIGSIZE = (9, 6)  # 3:2 aspect ratio
LW = 0.75


def main():
    d = np.load(CACHE)
    n = d["noise_levels"]
    obs = float(d["obs_noise_std"])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(n, d["rmse_zeta_sweep"],     "b-o", linewidth=LW, markersize=6, label="Zeta filter")
    ax.loglog(n, d["rmse_mahony_sweep"],   "r-s", linewidth=LW, markersize=6, label="Mahony filter")
    ax.loglog(n, d["rmse_madgwick_sweep"], "m-d", linewidth=LW, markersize=6, label="Madgwick filter")
    ax.loglog(n, d["rmse_mekf_sweep"],     "g-^", linewidth=LW, markersize=6, label="MEKF")
    ax.set_xlabel(r"Gyroscope noise intensity $\sigma_g^2$ (rad$^2$/s)")
    ax.set_ylabel("RMSE (deg)")
    ax.set_title(r"Accuracy vs. Gyroscope Noise (Isotropic $\sigma_a = \sigma_m = %.2f$)" % obs)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    plt.tight_layout()
    fig.savefig("fig_iso_noise_sweep_3x2.pdf", dpi=150, bbox_inches="tight")
    fig.savefig("fig_iso_noise_sweep_3x2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved: fig_iso_noise_sweep_3x2.pdf, fig_iso_noise_sweep_3x2.png")


if __name__ == "__main__":
    main()
