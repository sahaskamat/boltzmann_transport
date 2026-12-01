"""Fit several ADMR temperatures with one shared interlayer hopping."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache

import numpy as np
import scipy
from scipy.optimize import brentq, differential_evolution

from fitting import AFM_KERNEL, DELTA_IN_K
from transport.conductivity import Conductivity
from transport.wrappers import create_dispersion, create_FS, create_SM, polar_to_cartesian


def _models_at_hopping(tz, band, mesh, afm):
    dispersion = create_dispersion(Tzmultvalue=tz, **band)
    surface = create_FS(dispersion, **mesh)

    @lru_cache(maxsize=16)
    def model(strength):
        params = [(AFM_KERNEL, DELTA_IN_K, dict(afm, strength=strength))]
        return Conductivity(create_SM(dispersion, surface, 0, params))

    return model


def fit_admr_manytemps(
    temperatures, theta_array, azimuths, measured_rhozz, fit_mask, *,
    sample, B, band, mesh, afm, bounds, coarse_tilts, optimizer,
    angle_workers=6, log_path=None, on_evaluation=None,
):
    """Return the joint fit and predictions in (temperature, azimuth, tilt) order."""
    log_path = log_path or f"fit_manytemps_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    settings = dict(
        temperatures=list(temperatures), theta_array=np.asarray(theta_array).tolist(),
        azimuths=list(azimuths), measured_rhozz=np.asarray(measured_rhozz).tolist(),
        fit_mask=np.asarray(fit_mask).tolist(), sample=sample, B=B, band=band,
        mesh=mesh, afm=afm, bounds=bounds, coarse_tilts=np.asarray(coarse_tilts).tolist(),
        optimizer=optimizer, angle_workers=angle_workers,
    )

    with open(log_path, "x", encoding="utf-8") as log:
        def save(kind, **record):
            print(json.dumps(dict(type=kind, **record), allow_nan=False), file=log, flush=True)

        save("run", fit=settings, kernel=AFM_KERNEL, delta_in_k=DELTA_IN_K,
             versions=dict(numpy=np.__version__, scipy=scipy.__version__))
        result, predictions = _search(save, on_evaluation, **settings)
        save("result", **result)

    return dict(result, log_path=str(log_path)), predictions


def _search(save, on_evaluation, *, temperatures, theta_array, azimuths, measured_rhozz,
            fit_mask, B, band, mesh, afm, bounds, coarse_tilts, optimizer, angle_workers, **_):
    theta = np.asarray(theta_array)
    data, keep = np.asarray(measured_rhozz), np.asarray(fit_mask)
    coarse_keep = keep & np.isin(theta, coarse_tilts)
    fields = [polar_to_cartesian(B, tilt, phi) for phi in azimuths for tilt in theta]
    zero_field = polar_to_cartesian(B, 0, 0)
    at_zero = np.tile(theta == 0, len(azimuths))
    rate_bounds, strength_bounds, tz_bounds = (
        bounds[name] for name in ("invtau_iso", "strength", "Tzmultvalue")
    )
    evaluations = 0
    reseed = optimizer.get("reseed", False)

    def record(i, tz, stage, trial, predictions):
        nonlocal evaluations
        evaluations += 1
        save("evaluation", evaluation=evaluations, temperature=temperatures[i],
             Tzmultvalue=float(tz), stage=stage, **trial)
        if on_evaluation is not None:
            on_evaluation(i, predictions, evaluations, stage, trial["sse"])

    with ThreadPoolExecutor(max_workers=angle_workers) as pool:
        def profile(tz, stage, guesses=None):
            make_model = _models_at_hopping(tz, band, mesh, afm)
            shape_only = stage == "coarse"

            @lru_cache(maxsize=16)
            def prepare(strength):
                model = make_model(strength)
                zero_matrix = model.SMInstance.matrix_at_field(zero_field)
                endpoints = [model.rhozz(zero_matrix, rate) for rate in rate_bounds]
                return model, zero_matrix, min(endpoints), max(endpoints)

            fitted = []
            for i, measured in enumerate(data):
                mask = coarse_keep[i] if shape_only else keep[i]
                indices = np.flatnonzero(mask)
                observed = measured.ravel()[indices]
                zero_values = measured[:, theta == 0][keep[i][:, theta == 0]]
                anchor = float(zero_values.mean())
                trials = []

                def evaluate(target, strength):
                    model, zero_matrix, minimum, maximum = prepare(float(strength))
                    rho_zero = float(np.clip(target, minimum, maximum))
                    rate = brentq(lambda value: model.rhozz(zero_matrix, value) - rho_zero,
                                  *rate_bounds, xtol=1e-9)
                    rho = np.array(list(pool.map(
                        lambda j: rho_zero if at_zero[j] else model.rhozz_at_field(fields[j], rate), indices,
                    )))
                    residuals = rho - observed
                    if shape_only:
                        residuals -= residuals.mean()
                    sse = float(residuals @ residuals)
                    if shape_only:
                        sse += len(zero_values) * (rho_zero - anchor) ** 2

                    predictions = np.full(measured.shape, np.nan)
                    predictions.flat[indices] = rho
                    trial = dict(invtau_iso=float(rate), strength=float(strength),
                                 rho_zero=rho_zero, sse=sse)
                    trials.append((trial, predictions))
                    record(i, tz, stage, trial, predictions)
                    return sse

                def best_trial():
                    return min(trials, key=lambda trial: trial[0]["sse"])

                def center_scale():
                    best, curve = best_trial()
                    offset = np.mean(curve[mask] - observed)
                    evaluate(best["rho_zero"] - offset, best["strength"])

                if shape_only:
                    start = None if guesses is None else [guesses[i]["strength"]]
                    differential_evolution(lambda x: evaluate(anchor, x[0]), [strength_bounds],
                                           x0=start, **optimizer["coarse"])
                else:
                    guess = guesses[i]
                    seed_sse = evaluate(guess["rho_zero"], guess["strength"])
                    if reseed:
                        center_scale()
                        guess, _ = best_trial()
                        seed_sse = guess["sse"]
                    # The zero-tilt residual alone limits how far a better fit can move.
                    radius = np.sqrt(seed_sse / len(zero_values))
                    target_bounds = (anchor - radius, anchor + radius)
                    start = [np.clip(guess["rho_zero"], *target_bounds), guess["strength"]]
                    differential_evolution(lambda x: evaluate(*x), [target_bounds, strength_bounds],
                                           x0=start, **optimizer["refine"])
                    if reseed:
                        center_scale()
                fitted.append(best_trial())

            parameters, predictions = zip(*fitted)
            score = sum(row["sse"] for row in parameters)
            save("profile", stage=stage, Tzmultvalue=tz, sse=score, by_temperature=parameters)
            return score, tz, parameters, np.array(predictions)

        start = optimizer.get("joint_start")
        if start is None:
            grid = np.linspace(*tz_bounds, optimizer["tz_points"])
            coarse = sorted((profile(float(tz), "coarse") for tz in np.unique(grid)), key=lambda row: row[0])
            refined = {}

            def refine(tz, guesses, new_hopping=False):
                if tz not in refined:
                    if reseed and new_hopping:
                        _, _, guesses, _ = profile(tz, "coarse", guesses)
                    refined[tz] = profile(tz, "full_grid", guesses)

            for _, tz, guesses, _ in coarse[:optimizer["tz_finalists"]]:
                refine(tz, guesses)

            step = (grid[-1] - grid[0]) / (len(grid) - 1)
            for _ in range(optimizer["tz_refine_rounds"]):
                step /= 2
                _, center, guesses, _ = min(refined.values(), key=lambda row: row[0])
                for tz in np.clip([center - step, center + step], *tz_bounds):
                    refine(float(tz), guesses, new_hopping=True)
            score, tz, parameters, predictions = min(refined.values(), key=lambda row: row[0])
            start = [tz, *(row[key] for row in parameters for key in ("invtau_iso", "strength"))]

        if optimizer.get("joint_steps", 0) or "joint_start" in optimizer:
            @lru_cache(maxsize=3)
            def models(tz):
                return _models_at_hopping(tz, band, mesh, afm)

            def evaluate_joint(point, i, stage):
                tz = float(point[0])
                rate, strength = map(float, point[1 + 2*i:3 + 2*i])
                model = models(tz)(strength)
                indices = np.flatnonzero(keep[i])
                rho = list(pool.map(lambda j: model.rhozz_at_field(fields[j], rate), indices))
                predictions = np.full(data[i].shape, np.nan)
                predictions.flat[indices] = rho
                residuals = (predictions - data[i])[keep[i]]
                trial = dict(invtau_iso=rate, strength=strength, sse=float(residuals @ residuals))
                record(i, tz, stage, trial, predictions)
                return residuals, trial, predictions

            limits = [tz_bounds] + [rate_bounds, strength_bounds] * len(temperatures)
            tz, parameters, predictions = _refine_joint(start, limits, len(temperatures),
                                                         optimizer.get("joint_steps", 0), evaluate_joint)
            score = sum(row["sse"] for row in parameters)

    by_temperature = [
        dict(temperature=temp, rms=float(np.sqrt(row["sse"] / mask.sum())), **row)
        for temp, row, mask in zip(temperatures, parameters, keep)
    ]
    return dict(Tzmultvalue=tz, sse=score, rms=float(np.sqrt(score / keep.sum())),
                nfev=evaluations, points=int(keep.sum()), by_temperature=by_temperature), predictions


def _refine_joint(start, bounds, ntemps, iterations, evaluate):
    """Use local sensitivities to improve the joint fit within the physical bounds."""
    lower, upper = np.array(bounds).T
    width = upper - lower
    steps = np.r_[5e-6, np.tile([0.001, 0.01], ntemps)]
    point = np.clip(start, lower, upper)

    def all_temperatures(p, stage):
        return [evaluate(p, i, stage) for i in range(ntemps)]

    def loss(fit):
        return sum(row[1]["sse"] for row in fit)

    fit = all_temperatures(point, "joint_start")
    for _ in range(iterations):
        residuals = np.concatenate([row[0] for row in fit])
        slices = np.cumsum([0, *(len(row[0]) for row in fit)])
        jac = np.zeros((len(residuals), len(point)))
        for j in np.flatnonzero(width):
            hi, lo = point.copy(), point.copy()
            hi[j] = min(upper[j], point[j] + steps[j])
            lo[j] = max(lower[j], point[j] - steps[j])
            temperature_indices = range(ntemps) if j == 0 else [(j - 1) // 2]
            for i in temperature_indices:
                high = evaluate(hi, i, "joint_sensitivity")[0]
                low = evaluate(lo, i, "joint_sensitivity")[0]
                jac[slices[i]:slices[i+1], j] = (high - low) / (hi[j] - lo[j])

        step = np.linalg.lstsq(jac * width, residuals, rcond=3e-6)[0] * width
        for fraction in (1, 0.5, 0.25, 0.125):
            trial = np.clip(point - fraction * step, lower, upper)
            candidate = all_temperatures(trial, "joint_refinement")
            if loss(candidate) < loss(fit):
                point, fit = trial, candidate
                break
        else:
            break

    _, parameters, predictions = zip(*fit)
    return float(point[0]), parameters, np.array(predictions)
