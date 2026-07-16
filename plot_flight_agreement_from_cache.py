"""Replot fig_flight_agreement (log deviation scale) from cached data.

Reproduces the fig_flight_agreement.pdf/.png panel exactly as
run_flight.py would emit it (raw per-sample deviations, same colors and
legend RMS values), but reads the deviation traces from cache_flight.npz
instead of re-running the filters. Emits:

    fig_flight_agreement.pdf/.png   (in the current directory)

Run from the repository root (after run_flight.py). No filter is re-run.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE = "cache_flight.npz"


def main():
    d = np.load(CACHE)
    t = d["t"]
    dt = float(t[1] - t[0])
    skip = int(30 / dt)
    dev = {"Zeta": d["dev_zeta"], "Mahony": d["dev_mahony"],
           "Madgwick": d["dev_madgwick"]}

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    for name, color in [("Zeta", 'b'), ("Mahony", 'r'), ("Madgwick", 'm')]:
        ax.plot(t, dev[name], color, alpha=0.7,
                label=f'{name} (RMS {np.sqrt(np.mean(dev[name][skip:]**2)):.2f}°)')
    ax.set_xlabel('time (s)'); ax.set_ylabel('angle to MEKF (deg)')
    ax.set_yscale('log')
    ax.set_ylim(bottom=0.1)
    ax.legend(); ax.grid(alpha=0.3, which='both')
    ax.set_title('Deviation from the MEKF reference — recorded flight')
    plt.tight_layout()
    plt.savefig('fig_flight_agreement.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_flight_agreement.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_flight_agreement.pdf")
    for name in dev:
        print(f"  {name}: RMS(after 30 s) "
              f"{np.sqrt(np.mean(dev[name][skip:]**2)):.2f} deg, "
              f"max {dev[name].max():.1f} deg")


if __name__ == '__main__':
    main()
