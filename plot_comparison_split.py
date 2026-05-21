"""Split fig_comparison into three separate 4:1 panels from cached data.

Reads cache_anisotropic.npz (the cache written by run.py) and
emits three independent figures with the same 4:1 aspect ratio:

    fig_comparison_error.png/pdf  - angular error for all four filters
    fig_comparison_kappa.png/pdf  - Zeta concentration with kappa_eq markers
    fig_comparison_omega.png/pdf  - true body-frame angular velocity

No simulation is re-run; only the cached arrays are consumed.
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
FIGSIZE = (12, 3)  # 4:1 aspect ratio


def save(fig, base):
    fig.savefig(f"{base}.pdf", dpi=150, bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {base}.pdf, {base}.png")


def plot_error(d):
    t = d["t"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(t, d["err_zeta"],     "b-", linewidth=0.75, alpha=0.8, label="Zeta filter")
    ax.plot(t, d["err_mahony"],   "r-", linewidth=0.75, alpha=0.8, label="Mahony filter")
    ax.plot(t, d["err_madgwick"], "m-", linewidth=0.75, alpha=0.8, label="Madgwick filter")
    ax.plot(t, d["err_mekf"],     "g-", linewidth=0.75, alpha=0.8, label="MEKF")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular error (deg)")
    ax.set_title("Attitude Estimation Error")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=4, loc="upper right")
    plt.tight_layout()
    save(fig, "fig_comparison_error")


def plot_kappa(d):
    t = d["t"]
    concentration = d["concentration"]
    kappa_obs = float(d["kappa_obs"])
    gyro = float(d["gyro_noise_intensity"])
    dt = float(d["dt"])
    alpha = 2.0 / 3.0
    kappa_eq = np.sqrt(kappa_obs / (alpha * gyro * dt))
    threshold_95 = 0.95 * kappa_eq

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(t, concentration, "b-", linewidth=0.75)
    ax.axhline(kappa_eq,    color="r", linestyle="--", linewidth=0.5, alpha=0.7,
               label=r"$\kappa_{\mathrm{eq}} \approx %.0f$" % kappa_eq)
    ax.axhline(threshold_95, color="k", linestyle=":",  linewidth=0.5, alpha=0.5,
               label=r"$0.95\,\kappa_{\mathrm{eq}} \approx %.0f$" % threshold_95)

    settled_idx = np.where(concentration >= threshold_95)[0]
    if len(settled_idx) > 0:
        t_95 = t[settled_idx[0]]
        ax.plot(t_95, concentration[settled_idx[0]], "ko", markersize=5)
        ax.axvline(t_95, color="k", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.annotate(f"95% at $t = {t_95:.2f}$ s",
                    xy=(t_95, concentration[settled_idx[0]]),
                    xytext=(t_95 + 1.0, kappa_eq * 0.5),
                    arrowprops=dict(arrowstyle="->", color="black", alpha=0.7),
                    fontsize=12)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Concentration $\kappa = \|\hat\zeta\|$")
    ax.set_title("Filter Concentration (Zeta Filter)")
    ax.set_xlim(0, 5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    save(fig, "fig_comparison_kappa")


def plot_omega(d):
    t = d["t"]
    omega_true = d["omega_true"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(t, np.degrees(omega_true[:, 0]), "r-", linewidth=0.75, label=r"$\omega_x$")
    ax.plot(t, np.degrees(omega_true[:, 1]), "g-", linewidth=0.75, label=r"$\omega_y$")
    ax.plot(t, np.degrees(omega_true[:, 2]), "b-", linewidth=0.75, label=r"$\omega_z$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular velocity (deg/s)")
    ax.set_title("True Angular Velocity (Body Frame)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, loc="upper right")
    plt.tight_layout()
    save(fig, "fig_comparison_omega")


if __name__ == "__main__":
    d = np.load(CACHE)
    plot_error(d)
    plot_kappa(d)
    plot_omega(d)
