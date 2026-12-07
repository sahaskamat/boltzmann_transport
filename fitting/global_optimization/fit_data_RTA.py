"""Fit the scans below, or pass a JSONL log to replay a joint fit."""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from fit_data import make_fit_plotter
from fitting_RTA import fit_admr_RTA
from transport.wrappers import load_data_nov2026


sample = "LSCO-2609-24A"
temperatures, B = (15, 25, 35, 50), 41.5
azimuths = (0, 45)
theta_array = np.sort(np.r_[np.linspace(-14, 100, 20), 0])
coarse_tilts = theta_array #[[1, 3, 8, 12, 14, 18, 20]]

band = dict(T=190e-3, T1multvalue=-0.132, T11multvalue=0.066, mumultvalue=0.81)
# Set band_bounds to None to fit only Tzmultvalue and the rates.
band_bounds = None
mesh = dict(res_z=20, res_xy=100)
bounds = dict(invtau_iso=(1.0, 40.0), invtau_aniso=(0.0, 500.0), Tzmultvalue=(0.015, 0.10))
optimizer = dict(
    tz_points=20, tz_finalists=5, joint_steps=100,
    coarse=dict(seed=271, popsize=10, maxiter=1000, polish=False, tol=0.001),
)
angle_workers = 6


def fit_sample(sample, temperatures, B, *, theta_ranges=None):
    """Fit the sample with optional {temperature: (min_theta, max_theta)} limits."""
    theta_ranges = theta_ranges or {}
    shape = (len(temperatures), len(azimuths), len(theta_array))
    measured, keep = np.empty(shape), np.empty(shape, dtype=bool)
    for i, temp in enumerate(temperatures):
        low, high = theta_ranges.get(temp, (-np.inf, np.inf))
        for j, phi in enumerate(azimuths):
            theta, rho = load_data_nov2026(sample=sample, field=B, phi=phi, temp=temp)
            tilts, groups = np.unique(theta, return_inverse=True)
            averaged = np.bincount(groups, weights=rho) / np.bincount(groups)
            measured[i, j] = np.interp(theta_array, tilts, averaged)
            keep[i, j] = (theta_array >= max(low, tilts[0])) & (theta_array <= min(high, tilts[-1]))
        if not keep[i].any():
            raise ValueError(f"No fit angles in the requested range at {temp:g} K.")
    return _run_fit(
        temperatures=temperatures, theta_array=theta_array, azimuths=azimuths,
        measured_rhozz=measured, fit_mask=keep, sample=sample, B=B, band=band,
        mesh=mesh, bounds=bounds, coarse_tilts=coarse_tilts,
        optimizer=optimizer, angle_workers=angle_workers, band_bounds=band_bounds,
    )


def _run_fit(**settings):
    theta = np.asarray(settings["theta_array"])
    masks = np.asarray(settings["fit_mask"])
    selected = masks.any(axis=1)
    plotters = [
        make_fit_plotter(theta[use], settings["azimuths"], data[:, use], temp,
                         settings["B"], keep[:, use], sample=settings["sample"])
        for temp, data, keep, use in zip(
            settings["temperatures"], np.asarray(settings["measured_rhozz"]), masks, selected,
        )
    ]
    plt.show(block=False)

    def update(i, predictions, evaluation=None, stage=None, score=None):
        plotters[i](predictions[:, selected[i]], evaluation, stage, score)

    result, predictions = fit_admr_RTA(**settings, on_evaluation=update)
    print(f"Shared Tzmultvalue = {result['Tzmultvalue']:.8g}")
    for name, value in result["band"].items():
        print(f"Shared {name} = {value:.8g}")
    if "T_interval_eV" in result:
        lower, upper = result["T_interval_eV"]
        print(f"Equivalent T range {lower:.6g} to {upper:.6g} eV")
    print("Temperature (K)    invtau_iso (ps^-1)    invtau_aniso (ps^-1)      RMS (mOhm cm)")
    for i, (row, curve) in enumerate(zip(result["by_temperature"], predictions)):
        print(f"{row['temperature']:15g}    {row['invtau_iso']:18.6g}    "
              f"{row['invtau_aniso']:20.6g}    {row['rms']:13.6g}")
        update(i, curve)
    print(f"Joint RMS = {result['rms']:.6g} mOhm cm across {result['points']} points")
    print(f"Log written to {result['log_path']}")
    return result, predictions


def main(replay_log=None):
    if replay_log:
        with open(replay_log, encoding="utf-8") as log:
            settings = json.loads(log.readline())["fit"]
        _run_fit(**settings)
    else:
        fit_sample(sample, temperatures, B)
    plt.show()


if __name__ == "__main__":
    main(*sys.argv[1:])
