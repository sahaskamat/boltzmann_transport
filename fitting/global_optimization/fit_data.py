"""Run python fit_data.py, or python fit_data.py LOG.jsonl to replay a fit."""

import json
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from fitting import PARAMETER_NAMES, fit_admr
from transport.wrappers import load_data_nov2026


# Run from the project root and set sample to your data folder name.
sample = "LSCO-2609-27E"
temperature, B = 25, 41.5
azimuths = (0, 45)
theta_array = np.sort(np.r_[np.linspace(-14, 100, 20), 0])
coarse_tilts = theta_array[[1, 3, 8, 12, 14, 18, 20]]

# Fixed band and AFM parameters for the 25 K fit.
band = dict(T=190e-3, T1multvalue=-0.132, T11multvalue=0.066, mumultvalue=0.81)
mesh = dict(res_z=20, res_xy=100)
afm = dict(spread_xy=0.130, n=4)

bounds = dict(
    invtau_iso=(1.0, 40.0),
    strength=(-5.0, 14.0),
    Tzmultvalue=(0.015, 0.075),
)

optimizer = dict(
    coarse_seeds=(271, 891),
    coarse=dict(popsize=5, maxiter=12, polish=False, tol=0.002),
    refine=dict(seed=239, popsize=3, maxiter=8, polish=False, tol=0.0005),
)
angle_workers = 6  # Parallel field-angle solves.


def make_fit_plotter(theta_array, azimuths, measured_rhozz, temperature, B, fit_mask=None, *, sample=None):
    fig, (absolute, normalized) = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
    theta_array, measured_rhozz = np.asarray(theta_array), np.asarray(measured_rhozz)
    fit_mask = np.broadcast_to(True if fit_mask is None else fit_mask, measured_rhozz.shape)
    reference = np.argmin(np.abs(theta_array))
    model_lines = []
    for phi, measured, keep in zip(azimuths, measured_rhozz, fit_mask):
        model_line, = absolute.plot([], [], "-o", ms=3, label=f"Model, {phi:g}°")
        color = model_line.get_color()
        absolute.plot(theta_array[keep], measured[keep], ".", color=color, label=f"Data, {phi:g}°")
        normalized_line, = normalized.plot([], [], "-o", ms=3, color=color)
        normalized.plot(theta_array[keep], measured[keep] / measured[reference], ".", color=color)
        model_lines.append((model_line, normalized_line))

    absolute.set_ylabel(r"$\rho_{zz}$ (m$\Omega$ cm)")
    normalized.set_ylabel(r"$\rho_{zz}(\theta)/\rho_{zz}(\theta_{\mathrm{ref}})$")
    fig.supxlabel(r"Tilt $\theta$ (degrees)")
    absolute.legend()
    title = f"{sample or 'LSCO'} ADMR at {temperature:g} K and {B:g} T"
    fig.suptitle(title)

    def update(predictions, evaluation=None, stage=None, score=None):
        if not plt.fignum_exists(fig.number):
            return
        if predictions is not None:
            for model, (model_line, normalized_line) in zip(predictions, model_lines):
                keep = np.isfinite(model)
                tilts, rho = theta_array[keep], model[keep]
                rho_ref = np.interp(theta_array[reference], tilts, rho) if rho.size else 1.0
                model_line.set_data(tilts, rho)
                normalized_line.set_data(tilts, rho / rho_ref)
            for ax in (absolute, normalized):
                ax.relim()
                ax.autoscale_view()
        status = "Best fit"
        if evaluation is not None:
            status = f"Evaluation {evaluation} · {stage.replace('_', ' ')}"
            status += f" · SSE {score:.5g}" if score is not None else " · no prediction"
        fig.suptitle(f"{title}\n{status}")
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    return update


def plot_fit(theta_array, azimuths, measured_rhozz, predictions, temperature, B, fit_mask=None):
    update = make_fit_plotter(theta_array, azimuths, measured_rhozz, temperature, B, fit_mask)
    update(predictions)
    plt.show()


def fit_sample(sample, temperature, B):
    """Fit one sample at the given temperature (K) and magnetic field (T)."""
    measured_rhozz, fit_mask = [], []
    for phi in azimuths:
        theta, rho = load_data_nov2026(sample=sample, field=B, phi=phi, temp=temperature)
        # Average repeated measurements at each tilt before linear interpolation.
        measured_theta, groups = np.unique(theta, return_inverse=True)
        mean_rho = np.bincount(groups, weights=rho) / np.bincount(groups)
        measured_rhozz.append(np.interp(theta_array, measured_theta, mean_rho))
        fit_mask.append((theta_array >= measured_theta[0]) & (theta_array <= measured_theta[-1]))
    return _run_fit(
        theta_array=theta_array, azimuths=azimuths, measured_rhozz=measured_rhozz,
        sample=sample, temperature=temperature, B=B, band=band, mesh=mesh, afm=afm,
        bounds=bounds, angle_workers=angle_workers, optimizer=optimizer,
        coarse_tilts=coarse_tilts, fit_mask=fit_mask, disp=True,
    )


def _run_fit(**settings):
    measured_rhozz = settings["measured_rhozz"]
    fit_mask = settings.get("fit_mask")
    update_plot = make_fit_plotter(
        settings["theta_array"], settings["azimuths"], measured_rhozz,
        settings["temperature"], settings["B"], fit_mask, sample=settings.get("sample"),
    )
    plt.show(block=False)
    start = perf_counter()
    result, predictions = fit_admr(**settings, on_evaluation=update_plot)

    for name, value in zip(PARAMETER_NAMES, result.x):
        print(f"{name} = {value:.6g}")
    points = np.size(measured_rhozz) if fit_mask is None else np.count_nonzero(fit_mask)
    print(f"RMS residual = {np.sqrt(result.fun / points):.6g} mOhm cm")
    print(f"{result.message} ({result.nfev} evaluations, {perf_counter() - start:.1f} s)")
    update_plot(predictions)
    return result, predictions


def main(replay_log=None):
    if replay_log:
        with open(replay_log, encoding="utf-8") as log:
            settings = json.loads(log.readline())["fit"]
        _run_fit(**settings)
    else:
        fit_sample(sample, temperature, B)
    plt.show()


if __name__ == "__main__":
    main(*sys.argv[1:])
