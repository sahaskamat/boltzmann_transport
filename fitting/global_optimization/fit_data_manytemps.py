"""Fit the scans below, or pass a JSONL log to replay a joint fit."""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from fit_data import make_fit_plotter
from fitting_manytemps import fit_admr_manytemps
from transport.wrappers import load_data_nov2026


sample = "LSCO-2609-27E"
temperatures, B = (15, 25, 35, 50), 41.5
azimuths = (0, 45)
theta_array = np.sort(np.r_[np.linspace(-14, 100, 20), 0])
coarse_tilts = theta_array[[1, 3, 8, 12, 14, 18, 20]]

band = dict(T=190e-3, T1multvalue=-0.132, T11multvalue=0.066, mumultvalue=0.86)
mesh = dict(res_z=20, res_xy=100)
afm = dict(spread_xy=0.130, n=4)
bounds = dict(invtau_iso=(1.0, 40.0), strength=(-5.0, 14.0), Tzmultvalue=(0.015, 0.075))
optimizer = dict(
    tz_points=9, tz_finalists=2, tz_refine_rounds=2, reseed=True, joint_steps=10,
    coarse=dict(seed=271, popsize=5, maxiter=20, polish=False),
    refine=dict(seed=239, popsize=5, maxiter=20, polish=False),
)
angle_workers = 6


def fit_sample(sample, temperatures, B):
    shape = (len(temperatures), len(azimuths), len(theta_array))
    measured, keep = np.empty(shape), np.empty(shape, dtype=bool)
    for i, temp in enumerate(temperatures):
        for j, phi in enumerate(azimuths):
            theta, rho = load_data_nov2026(sample=sample, field=B, phi=phi, temp=temp)
            tilts, groups = np.unique(theta, return_inverse=True)
            averaged = np.bincount(groups, weights=rho) / np.bincount(groups)
            measured[i, j] = np.interp(theta_array, tilts, averaged)
            keep[i, j] = (theta_array >= tilts[0]) & (theta_array <= tilts[-1])
    return _run_fit(
        temperatures=temperatures, theta_array=theta_array, azimuths=azimuths,
        measured_rhozz=measured, fit_mask=keep, sample=sample, B=B, band=band,
        mesh=mesh, afm=afm, bounds=bounds, coarse_tilts=coarse_tilts,
        optimizer=optimizer, angle_workers=angle_workers,
    )


def _run_fit(**settings):
    plotters = [
        make_fit_plotter(settings["theta_array"], settings["azimuths"], data, temp,
                         settings["B"], keep, sample=settings["sample"])
        for temp, data, keep in zip(settings["temperatures"], settings["measured_rhozz"], settings["fit_mask"])
    ]
    plt.show(block=False)

    def update(i, predictions, evaluation, stage, score):
        plotters[i](predictions, evaluation, stage, score)

    result, predictions = fit_admr_manytemps(**settings, on_evaluation=update)
    print(f"Shared Tzmultvalue = {result['Tzmultvalue']:.8g}")
    print("Temperature (K)    invtau_iso (ps^-1)    strength    RMS (mOhm cm)")
    for row, plot, curve in zip(result["by_temperature"], plotters, predictions):
        print(f"{row['temperature']:15g}    {row['invtau_iso']:18.6g}    "
              f"{row['strength']:8.6g}    {row['rms']:13.6g}")
        plot(curve)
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
