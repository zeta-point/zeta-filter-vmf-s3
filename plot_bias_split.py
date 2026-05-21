"""Replot fig_bias and fig_bias_sweep as two separate images.

Reads cache_anisotropic.npz and emits:

    fig_bias_4x1.png/pdf       - time-series bias error, 4:1 aspect
    fig_bias_sweep_3x1.png/pdf - RMSE vs bias magnitude, 3:1 aspect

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

CACHE = "cache_anisotropic.npz"
FIGSIZE_BIAS_TIME = (12, 3)  # 4:1
FIGSIZE_BIAS_SWEEP = (12, 4)  # 3:1
LW = 0.75


def plot_bias_time(d):
    t = d["t"]
    rmse_z = float(np.sqrt(np.mean(d["err_zeta_b"][1500:]**2)))
    rmse_h = float(np.sqrt(np.mean(d["err_mahony_b"][1500:]**2)))
    rmse_d = float(np.sqrt(np.mean(d["err_madgwick_b"][1500:]**2)))
    rmse_k = float(np.sqrt(np.mean(d["err_mekf_b"][1500:]**2)))
    fig, ax = plt.subplots(figsize=FIGSIZE_BIAS_TIME)
    ax.plot(t, d["err_zeta_b"],     "b-", linewidth=LW, alpha=0.8, label=f"Zeta ({rmse_z:.2f}°)")
    ax.plot(t, d["err_mahony_b"],   "r-", linewidth=LW, alpha=0.8, label=f"Mahony ({rmse_h:.2f}°)")
    ax.plot(t, d["err_madgwick_b"], "m-", linewidth=LW, alpha=0.8, label=f"Madgwick ({rmse_d:.2f}°)")
    ax.plot(t, d["err_mekf_b"],     "g-", linewidth=LW, alpha=0.8, label=f"MEKF ({rmse_k:.2f}°)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular error (deg)")
    ax.set_title("Attitude Estimation Error with Gyroscope Bias")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=4, loc="upper right")
    plt.tight_layout()
    fig.savefig("fig_bias_4x1.pdf", dpi=150, bbox_inches="tight")
    fig.savefig("fig_bias_4x1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved: fig_bias_4x1.pdf, fig_bias_4x1.png")


def plot_bias_sweep(d):
    bias_deg = np.degrees(d["bias_magnitudes"])
    fig, ax = plt.subplots(figsize=FIGSIZE_BIAS_SWEEP)
    ax.loglog(bias_deg, d["rmse_zeta_bsweep"],     "b-o", linewidth=LW, markersize=6, label="Zeta filter")
    ax.loglog(bias_deg, d["rmse_mahony_bsweep"],   "r-s", linewidth=LW, markersize=6, label="Mahony filter")
    ax.loglog(bias_deg, d["rmse_madgwick_bsweep"], "m-d", linewidth=LW, markersize=6, label="Madgwick filter")
    ax.loglog(bias_deg, d["rmse_mekf_bsweep"],     "g-^", linewidth=LW, markersize=6, label="MEKF")
    ax.set_xlabel("Gyroscope bias magnitude (deg/s)")
    ax.set_ylabel("RMSE (deg)")
    ax.set_title(r"Accuracy vs. Gyroscope Bias ($\sigma_g^2 = 10^{-4}$ rad$^2$/s)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(ncol=4, loc="upper left")
    plt.tight_layout()
    fig.savefig("fig_bias_sweep_3x1.pdf", dpi=150, bbox_inches="tight")
    fig.savefig("fig_bias_sweep_3x1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved: fig_bias_sweep_3x1.pdf, fig_bias_sweep_3x1.png")


if __name__ == "__main__":
    d = np.load(CACHE)
    plot_bias_time(d)
    plot_bias_sweep(d)
