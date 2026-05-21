"""Replot fig_convergence at 3:1 aspect from cached data.

Reads cache_anisotropic.npz and emits a single 3:1 panel showing
the angular error of all four filters from a 180-degree wrong initial
condition:

    fig_convergence_3x1.png/pdf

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
FIGSIZE = (12, 4)  # 3:1 aspect ratio
LW = 0.75


def main():
    d = np.load(CACHE)
    t = d["t"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(t, d["err_zeta_conv"],     "b-", linewidth=LW, label="Zeta filter")
    ax.plot(t, d["err_mahony_conv"],   "r-", linewidth=LW, label="Mahony filter")
    ax.plot(t, d["err_madgwick_conv"], "m-", linewidth=LW, label="Madgwick filter")
    ax.plot(t, d["err_mekf_conv"],     "g-", linewidth=LW, label="MEKF")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular error (deg)")
    ax.set_title("Convergence from 180° Wrong Initial Condition")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=4, loc="upper right")
    plt.tight_layout()
    fig.savefig("fig_convergence_3x1.pdf", dpi=150, bbox_inches="tight")
    fig.savefig("fig_convergence_3x1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved: fig_convergence_3x1.pdf, fig_convergence_3x1.png")


if __name__ == "__main__":
    main()
