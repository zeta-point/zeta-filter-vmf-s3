"""Split the Bessel validation figure into two separate square plots.

Reuses the same data computation as plot_bessel_validation() in run.py
but emits two square 1:1 figures instead of one stacked 2-panel figure:

    fig_bessel_ratio.png/pdf  - top panel: exact vs asymptotic Bessel ratio
    fig_bessel_error.png/pdf  - bottom panel: relative approximation error
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ive

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
})


def compute():
    kappa_range = np.logspace(-1, 3, 500)
    p = 4  # S^3
    v = p / 2
    A_exact = ive(v, kappa_range) / ive(v - 1, kappa_range)
    dk = kappa_range * 1e-5 + 1e-8
    A_plus = ive(v, kappa_range + dk) / ive(v - 1, kappa_range + dk)
    A_minus = ive(v, kappa_range - dk) / ive(v - 1, kappa_range - dk)
    A_prime = (A_plus - A_minus) / (2 * dk)
    ratio_exact = A_exact / A_prime
    alpha = 2.0 / (p - 1)
    ratio_asymptotic = alpha * kappa_range ** 2
    rel_error = np.abs(ratio_exact - ratio_asymptotic) / ratio_asymptotic
    return kappa_range, ratio_exact, ratio_asymptotic, rel_error


def plot_ratio(kappa, exact, asymptotic, out_base):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.loglog(kappa, exact, "b-", linewidth=2.5, label=r"Exact $A_p/A_p^\prime$")
    ax.loglog(kappa, asymptotic, "r--", linewidth=2.5,
              label=r"Asymptotic $\frac{2}{p-1}\kappa^2 = \frac{2}{3}\kappa^2$")
    ax.set_xlabel(r"Concentration $\kappa$")
    ax.set_ylabel(r"$A_p(\kappa) / A_p^\prime(\kappa)$")
    ax.set_title(r"Bessel Ratio vs. Asymptotic Approximation ($S^3$, $p=4$)")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    ax.set_box_aspect(1)  # force 1:1 axes within the square figure
    plt.tight_layout()
    plt.savefig(f"{out_base}.pdf", dpi=150, bbox_inches="tight")
    plt.savefig(f"{out_base}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_base}.pdf, {out_base}.png")


def plot_error(kappa, rel_error, out_base):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.loglog(kappa, rel_error * 100, "b-", linewidth=2.5)
    ax.axhline(y=1, color="r", linestyle="--", linewidth=2.5, alpha=0.7, label="1% error")
    start_idx = np.searchsorted(kappa, 20)
    below_1pct = np.where(rel_error[start_idx:] < 0.01)[0]
    if len(below_1pct) > 0:
        k_crossover = kappa[start_idx + below_1pct[0]]
        ax.axvline(x=k_crossover, color="gray", linestyle=":", linewidth=2.5)
        ax.annotate(f"$\\kappa = {k_crossover:.0f}$",
                    xy=(k_crossover, 1), xytext=(k_crossover * 3, 5),
                    arrowprops=dict(arrowstyle="->", color="black", alpha=0.7),
                    fontsize=22)
    ax.set_xlabel(r"Concentration $\kappa$")
    ax.set_ylabel("Relative error (%)")
    ax.set_title("Approximation Error")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    ax.set_box_aspect(1)
    plt.tight_layout()
    plt.savefig(f"{out_base}.pdf", dpi=150, bbox_inches="tight")
    plt.savefig(f"{out_base}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_base}.pdf, {out_base}.png")


if __name__ == "__main__":
    kappa, exact, asymptotic, rel_error = compute()
    plot_ratio(kappa, exact, asymptotic, "fig_bessel_ratio")
    plot_error(kappa, rel_error, "fig_bessel_error")
