"""Fit the LSCO transport model to ADMR curves at a fixed field magnitude."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from joblib import __version__ as joblib_version
from scipy import __version__ as scipy_version
from scipy.optimize import brentq, differential_evolution

from transport.conductivity import Conductivity
from transport.wrappers import create_dispersion, create_FS, create_SM, polar_to_cartesian


PARAMETER_NAMES = ("invtau_iso", "strength", "Tzmultvalue")
AFM_KERNEL, DELTA_IN_K = "pipidelta_exp", True


def _transport_model(strength, Tzmultvalue, band, mesh, afm):
    dispersion = create_dispersion(Tzmultvalue=Tzmultvalue, **band)
    surface = create_FS(dispersion, **mesh)
    scattering_params = [(AFM_KERNEL, DELTA_IN_K, dict(strength=strength, **afm))]
    return Conductivity(create_SM(dispersion, surface, 0, scattering_params))


def predict_rhozz(parameters, theta_array, azimuths, *, B, band, mesh, afm, angle_workers=4):
    """Return rho_zz in mOhm cm with one row per azimuth and one column per tilt."""
    invtau_iso, strength, Tzmultvalue = parameters
    model = _transport_model(strength, Tzmultvalue, band, mesh, afm)
    fields = [polar_to_cartesian(B, theta, phi) for phi in azimuths for theta in theta_array]

    with ThreadPoolExecutor(max_workers=angle_workers) as pool:
        rhozz = np.array(list(pool.map(lambda field: model.rhozz_at_field(field, invtau_iso), fields)))
    return rhozz.reshape(len(azimuths), len(theta_array))


def fit_admr(
    theta_array,
    azimuths,
    measured_rhozz,
    *,
    B,
    band,
    mesh,
    afm,
    bounds,
    initial=None,
    fit_mask=None,
    coarse_tilts=None,
    angle_workers=1,
    popsize=3,
    maxiter=8,
    seed=239,
    disp=False,
    sample=None,
    temperature=None,
    log_path=None,
    optimizer=None,
    on_evaluation=None,
):
    """Fit rho_zz and optionally call on_evaluation(predictions, number, stage, score)."""
    optimizer = optimizer or dict(
        coarse_seeds=(271, 891),
        coarse=dict(popsize=5, maxiter=12, polish=False, tol=0.002),
        refine=dict(popsize=popsize, maxiter=maxiter, seed=seed, polish=False, tol=0.0005),
    )
    theta_array, measured_rhozz = np.asarray(theta_array), np.asarray(measured_rhozz)
    if fit_mask is None:
        fit_mask = np.ones(measured_rhozz.shape, dtype=bool)
    if coarse_tilts is None:
        indices = np.rint(np.linspace(0, len(theta_array) - 1, 7)).astype(int)
        coarse_tilts = theta_array[indices]

    # Flat optimizer settings come from single-stage fit logs.
    search = _staged_search if "coarse" in optimizer else _direct_search
    return _run_logged_fit(
        search, log_path, on_evaluation, theta_array=theta_array, azimuths=azimuths,
        measured_rhozz=measured_rhozz, band=band, mesh=mesh, afm=afm,
        sample=sample, temperature=temperature, B=B, disp=disp,
        fit_mask=np.asarray(fit_mask, dtype=bool), coarse_tilts=coarse_tilts,
        initial=initial, bounds=bounds, angle_workers=angle_workers, optimizer=optimizer,
    )


def _run_logged_fit(search, log_path, on_evaluation, **fit_inputs):
    log_path = log_path or f"fit_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    settings = fit_inputs.copy()
    for name in ("theta_array", "azimuths", "measured_rhozz", "fit_mask", "coarse_tilts"):
        settings[name] = np.asarray(settings[name]).tolist()

    with open(log_path, "x", encoding="utf-8") as log:
        def save(record_type, **record):
            print(json.dumps(dict(type=record_type, **record), allow_nan=False), file=log, flush=True)

        evaluations = 0

        def record(parameters, score, rho, *, stage="direct", indices=None, **details):
            nonlocal evaluations
            evaluations += 1
            save("evaluation", evaluation=evaluations, stage=stage, parameters=parameters,
                 objective=score, **details)
            if on_evaluation is not None:
                if rho is not None and indices is not None:
                    grid = np.full(fit_inputs["measured_rhozz"].shape, np.nan)
                    grid.flat[indices] = rho
                    rho = grid
                on_evaluation(rho, evaluations, stage, score)

        save(
            "run", fit=settings, parameter_names=PARAMETER_NAMES,
            kernel=AFM_KERNEL, delta_in_k=DELTA_IN_K, method="differential_evolution",
            versions=dict(numpy=np.__version__, scipy=scipy_version, joblib=joblib_version),
        )
        if fit_inputs["disp"] or fit_inputs["optimizer"].get("disp", False):
            print(f"Fit log = {log_path}", flush=True)
        result, predictions = search(save, record, **fit_inputs)
        result.nfev = evaluations
        save(
            "result", parameters=result.x.tolist(), objective=float(result.fun),
            evaluations=result.nfev, generations=result.nit,
            success=bool(result.success), message=str(result.message),
        )

    result.log_path = str(log_path)
    return result, predictions


def _direct_search(_save, record, *, theta_array, azimuths, measured_rhozz, fit_mask, bounds,
                   initial, B, band, mesh, afm, angle_workers, optimizer, **_):
    """Replay logs from the single-stage fitter."""
    def predict(parameters):
        return predict_rhozz(parameters, theta_array, azimuths, B=B, band=band, mesh=mesh,
                             afm=afm, angle_workers=angle_workers)

    def objective(parameters):
        predictions = predict(parameters)
        score = float(np.sum((predictions - measured_rhozz)[fit_mask] ** 2))
        record(parameters.tolist(), score, predictions)
        return score

    result = differential_evolution(
        objective, [bounds[name] for name in PARAMETER_NAMES],
        x0=[initial[name] for name in PARAMETER_NAMES], **optimizer,
    )
    return result, predict(result.x)


def _staged_search(save, record, *, theta_array, azimuths, measured_rhozz, fit_mask, coarse_tilts,
                   bounds, B, band, mesh, afm, angle_workers, optimizer, disp, **_):
    parameter_bounds = np.array([bounds[name] for name in PARAMETER_NAMES])
    rate_bounds, (strength_min, strength_max), (tz_min, tz_max) = parameter_bounds
    full_indices = np.flatnonzero(fit_mask)
    coarse_indices = np.flatnonzero(fit_mask & np.isin(theta_array, coarse_tilts))
    observed = measured_rhozz.ravel()
    fields = [polar_to_cartesian(B, theta, phi) for phi in azimuths for theta in theta_array]
    zero_field = polar_to_cartesian(B, 0, 0)
    zero_on_grid = np.tile(theta_array == 0, len(azimuths))
    anchor = float(np.mean([
        np.interp(0, theta_array[keep], row[keep]) for row, keep in zip(measured_rhozz, fit_mask)
    ]))
    full_trials = []

    def score(residuals):
        return np.inf if residuals is None else float(residuals @ residuals)

    with ThreadPoolExecutor(max_workers=angle_workers) as pool:
        def predict_trial(target, strength, tz, indices):
            if not (strength_min <= strength <= strength_max and tz_min <= tz <= tz_max):
                return None, None
            model = _transport_model(strength, tz, band, mesh, afm)
            at_zero = model.SMInstance.matrix_at_field(zero_field)
            try:
                rate = brentq(lambda rate: model.rhozz(at_zero, rate) - target, *rate_bounds, xtol=1e-9)
            except ValueError:
                return None, None  # The target lies outside the achievable rate range.
            rho = pool.map(lambda i: target if zero_on_grid[i] else model.rhozz_at_field(fields[i], rate), indices)
            return [rate, strength, tz], np.array(list(rho))

        def evaluate(coordinates, indices, stage, shape_only=False):
            target, strength, tz = map(float, coordinates)
            parameters, rho = predict_trial(target, strength, tz, indices)
            if rho is None:
                record(None, None, None, stage=stage, coordinates=[target, strength, tz])
                return None
            residuals = rho - observed[indices]
            if shape_only:
                residuals -= np.mean(residuals)
            loss = score(residuals)
            record(parameters, loss, rho, stage=stage, indices=indices, coordinates=[target, strength, tz])
            if not shape_only:
                full_trials.append((loss, parameters, np.array(coordinates), residuals))
            return residuals

        candidates = []
        for seed in optimizer["coarse_seeds"]:
            coarse = differential_evolution(
                lambda shape: score(evaluate((anchor, *shape), coarse_indices, f"global_{seed}", True)),
                parameter_bounds[1:], seed=seed, **optimizer["coarse"],
            )
            score_coarse = float(coarse.fun) if np.isfinite(coarse.fun) else None
            if score_coarse is not None:
                candidates.append(np.r_[anchor, coarse.x])
            save("global_result", seed=seed, shape=coarse.x.tolist(), objective=score_coarse,
                 evaluations=coarse.nfev, message=str(coarse.message))
            if disp:
                print(f"Shape search {seed}: strength={coarse.x[0]:.6g}, Tzmultvalue={coarse.x[1]:.6g}", flush=True)

        for candidate in candidates:
            residuals = evaluate(candidate, full_indices, "full_grid")
            evaluate(candidate - [np.mean(residuals), 0, 0], full_indices, "full_grid")

        base_score, _, center, base = min(full_trials, key=lambda trial: trial[0])
        free = np.r_[True, parameter_bounds[1:, 0] != parameter_bounds[1:, 1]]
        steps = np.array([0.0005, 0.025, 0.00004])
        derivatives = []
        for delta, step in zip(np.diag(steps)[free], steps[free]):
            upper = evaluate(center + delta, full_indices, "coordinate_scaling")
            lower = evaluate(center - delta, full_indices, "coordinate_scaling")
            width = step * sum(value is not None for value in (upper, lower))
            upper = base if upper is None else upper
            lower = base if lower is None else lower
            derivatives.append((upper - lower) / (width or step))
        left, scales, right = np.linalg.svd(np.column_stack(derivatives), full_matrices=False)
        basis = np.zeros((len(center), len(scales)))
        basis[free] = np.divide(right.T, scales, out=np.zeros_like(right.T), where=scales > 0)
        shifted = center - basis @ (left.T @ base)
        if score(evaluate(shifted, full_indices, "population_seed")) < base_score:
            center = shifted
        radius = 0.7 * np.linalg.norm(base)
        save("refinement_coordinates", center=center.tolist(), basis=basis.tolist(), radius=radius,
             derivative_steps=steps.tolist())

        result = differential_evolution(
            lambda z: score(evaluate(center + basis @ z, full_indices, "full_grid_de")),
            [(-radius, radius)] * len(scales), x0=np.zeros(len(scales)), **optimizer["refine"],
        )
    result.fun, parameters, _, _ = min(full_trials, key=lambda trial: trial[0])
    result.x = np.array(parameters)
    predictions = predict_rhozz(result.x, theta_array, azimuths, B=B, band=band, mesh=mesh,
                                afm=afm, angle_workers=angle_workers)
    return result, predictions
