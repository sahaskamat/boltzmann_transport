"""Plot three ADMR features versus temperature. Run from the project root."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from transport.wrappers import load_data_nov2026


SAMPLE = "LSCO-2609-27E"
FIELD = 41.5
AZIMUTHS = (0, 45)
YAMAJI_WINDOW = (25, 55)  # Tilt in degrees.
MIN_PEAK_PROMINENCE = 0.005  # mOhm cm above the surrounding dips.


def scan_values(temperature, phi):
    theta, rho = load_data_nov2026(sample=SAMPLE, field=FIELD, phi=phi, temp=temperature)
    # Average repeated measurements at the same tilt before extracting values.
    theta, groups = np.unique(theta, return_inverse=True)
    rho = np.bincount(groups, weights=rho) / np.bincount(groups)
    rho_zero, rho_ninety = np.interp([0, 90], theta, rho, left=np.nan, right=np.nan)

    low, high = YAMAJI_WINDOW
    peaks, _ = find_peaks(rho, prominence=MIN_PEAK_PROMINENCE)
    peaks = peaks[(theta[peaks] >= low) & (theta[peaks] <= high)]
    rho_peak = rho[peaks].max() if peaks.size else np.nan
    return rho_peak - rho_zero, rho_zero - rho_ninety, rho_ninety


def main():
    folder = Path("data/admr_data/Maglab Nov 2026") / f"{FIELD:.1f}T" / SAMPLE
    scans = {
        (int(path.stem[1:].split("K_", 1)[0]), phi)
        for phi in AZIMUTHS
        for path in folder.glob(f"T*K_phi{phi}_B{FIELD:.1f}T.csv")
    }
    if not scans:
        raise FileNotFoundError(f"No ADMR scans found in {folder.resolve()}")
    temperatures = sorted({temperature for temperature, _ in scans})

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, layout="constrained")
    rho_ninety = {}
    for phi in AZIMUTHS:
        values = np.array([
            scan_values(temp, phi) if (temp, phi) in scans else (np.nan, np.nan, np.nan)
            for temp in temperatures
        ])
        peak_height, tilt_difference, rho_ninety[phi] = values.T
        label = rf"$\phi={phi}^\circ$"
        axes[0].plot(temperatures, peak_height, "-o", label=label)
        axes[1].plot(temperatures, tilt_difference, "-o", label=label)

    axes[2].plot(temperatures, rho_ninety[0] - rho_ninety[45], "-o")
    units = r" (m$\Omega$ cm)"
    axes[0].set_ylabel(r"$\rho_{zz}^{\mathrm{peak}}-\rho_{zz}(0^\circ)$" + units)
    axes[1].set_ylabel(r"$\rho_{zz}(0^\circ)-\rho_{zz}(90^\circ)$" + units)
    axes[2].set_ylabel(r"$\rho_{zz}(90^\circ,0^\circ)-\rho_{zz}(90^\circ,45^\circ)$" + units)
    axes[0].legend()
    axes[1].legend()
    for ax in axes[1:]:
        ax.axhline(0, color="0.7", linewidth=0.8, zorder=0)
    fig.supxlabel("Temperature (K)")
    fig.suptitle(f"{SAMPLE} at {FIELD:g} T")
    plt.show()


if __name__ == "__main__":
    main()
