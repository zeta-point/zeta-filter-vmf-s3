"""Replot fig_convergence (log error scale) from cached data.

Reproduces the fig_convergence.pdf/.png panel exactly as run.py would emit
it (same figure size, colors, labels), but reads the convergence error
traces from cache_anisotropic.npz instead of re-running the simulation.
Emits:

    fig_convergence.pdf/.png

No simulation is re-run.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE = "cache_anisotropic.npz"


def main():
    d = np.load(CACHE)
    t = d["t"]
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(t, d["err_zeta_conv"], 'b-', linewidth=1.5, label='Zeta filter')
    ax.plot(t, d["err_mahony_conv"], 'r-', linewidth=1.5, label='Mahony filter')
    ax.plot(t, d["err_madgwick_conv"], 'm-', linewidth=1.5, label='Madgwick filter')
    ax.plot(t, d["err_mekf_conv"], 'g-', linewidth=1.5, label='MEKF')
    ax.set_ylabel('Angular error (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Convergence from 180° Wrong Initial Condition')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig('fig_convergence.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_convergence.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_convergence.pdf")


if __name__ == '__main__':
    main()
