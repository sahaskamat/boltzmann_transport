"""Fit joint ADMR scans with diagonal RTA scattering and one shared band."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache

import numpy as np
import scipy
from scipy.optimize import brentq, differential_evolution

from transport.conductivity import Conductivity
from transport.wrappers import create_dispersion, create_FS, create_SM, polar_to_cartesian


BAND_RATIOS = ("mumultvalue", "T11multvalue", "T1multvalue")


def _transport(tz, band, mesh, fields):
    dispersion = create_dispersion(Tzmultvalue=tz, **band)
    surface = create_FS(dispersion, **mesh)
    # Changing the band can move the trial outside the closed radial FS mesh.
    kx, ky, kz = np.moveaxis(surface.FSorbits, -1, 0)
    if (not np.all(np.abs(dispersion.en_numeric(kx, ky, kz)) < 1e-6)
            or np.max(np.abs([kx, ky])) > np.pi / dispersion.a):
        return None
    scattering = create_SM(dispersion, surface, invtau_iso=0, invtau_aniso=1,
                           scattering_params_list=[])
    return Conductivity(scattering), scattering.A_Bindependent, [
        scattering.field_matrix(field) for field in fields
    ]


def _curve(model, rate, aniso, indices, pool):
    conductivity, unit_diagonal, fields = model
    diagonal = aniso * unit_diagonal
    return np.array(list(pool.map(
        lambda i: conductivity.rhozz(fields[i] + diagonal, rate), indices,
    )))


def predict_rhozz(parameters, theta_array, azimuths, *, B, band, mesh, angle_workers=6):
    """Return model resistivity in mOhm cm with shape (azimuth, tilt)."""
    rate, aniso, tz = parameters
    fields = [polar_to_cartesian(B, theta, phi) for phi in azimuths for theta in theta_array]
    model = _transport(tz, band, mesh, fields)
    with ThreadPoolExecutor(max_workers=angle_workers) as pool:
        rho = _curve(model, rate, aniso, range(len(fields)), pool)
    return rho.reshape(len(azimuths), len(theta_array))


def fit_admr_RTA(
    temperatures, theta_array, azimuths, measured_rhozz, fit_mask, *,
    sample, B, band, mesh, bounds, coarse_tilts, optimizer, band_bounds=None,
    angle_workers=6, log_path=None, on_evaluation=None,
):
    """Fit one shared band and two rates per temperature. Save inputs and trials."""
    settings = dict(
        temperatures=list(temperatures), theta_array=np.asarray(theta_array).tolist(),
        azimuths=list(azimuths), measured_rhozz=np.asarray(measured_rhozz).tolist(),
        fit_mask=np.asarray(fit_mask).tolist(), sample=sample, B=B, band=band, mesh=mesh,
        bounds=bounds, coarse_tilts=np.asarray(coarse_tilts).tolist(), optimizer=optimizer,
        band_bounds=band_bounds, angle_workers=angle_workers,
    )
    log_path = log_path or f"fit_RTA_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    with open(log_path, "x", encoding="utf-8") as log:
        def save(kind, **row):
            print(json.dumps(dict(type=kind, **row), allow_nan=False), file=log, flush=True)

        save("run", model="RTA cos^12(2 phi_k)", fit=settings,
             versions=dict(numpy=np.__version__, scipy=scipy.__version__))
        result, predictions = _search(save, on_evaluation, **settings)
        save("result", **result)
    return dict(result, log_path=str(log_path)), predictions


def _search(save, on_evaluation, *, temperatures, theta_array, azimuths, measured_rhozz,
            fit_mask, B, band, mesh, bounds, coarse_tilts, optimizer, band_bounds,
            angle_workers, **_):
    theta = np.array(theta_array)
    data, keep = np.array(measured_rhozz), np.array(fit_mask)
    fields = [polar_to_cartesian(B, t, phi) for phi in azimuths for t in theta]
    # Include the zero-tilt field even when the tilt grid omits zero.
    zero_index = len(fields)
    fields.append(polar_to_cartesian(B, 0, 0))
    zero_points = np.tile(theta == 0, len(azimuths))
    full_indices = [np.flatnonzero(mask) for mask in keep]
    coarse_indices = [
        np.flatnonzero(coarse) if coarse.any() else full
        for coarse, full in zip(keep & np.isin(theta, coarse_tilts), full_indices)
    ]
    anchors = []
    for curve, mask, indices in zip(data, keep, full_indices):
        at_zero = []
        for row, valid in zip(curve, mask):
            tilts = theta[valid]
            if tilts.size and tilts[0] <= 0 <= tilts[-1]:
                at_zero.append(np.interp(0, tilts, row[valid]))
        if at_zero:
            anchors.append((zero_index, np.mean(at_zero)))
        else:
            # Anchor to a measured tilt in the fit window when it excludes zero.
            index = indices[np.argmin(np.abs(theta[indices % len(theta)]))]
            anchors.append((index, curve.flat[index]))
    iso_bounds, aniso_bounds, tz_bounds = (bounds[name] for name in
                                          ("invtau_iso", "invtau_aniso", "Tzmultvalue"))
    evaluations = 0

    if band_bounds and "T" in band_bounds:
        band = dict(band, T=float(np.clip(band["T"], *band_bounds["T"])))

    def record(i, shared, stage, indices, rho, rate, aniso, score):
        nonlocal evaluations
        evaluations += 1
        result = dict(invtau_iso=float(rate), invtau_aniso=float(aniso), sse=float(score))
        save("evaluation", evaluation=evaluations, stage=stage, temperature=temperatures[i],
             **shared, **result)
        predictions = np.full(data[i].shape, np.nan)
        predictions.flat[indices] = rho
        if on_evaluation is not None:
            on_evaluation(i, predictions, evaluations, stage, score)
        return result, predictions

    with ThreadPoolExecutor(max_workers=angle_workers) as pool:
        ratios = [name for name in BAND_RATIOS if name in (band_bounds or {})]

        @lru_cache(maxsize=8)
        def model(tz, *values):
            return _transport(tz, dict(band, **dict(zip(ratios, values))), mesh, fields)

        @lru_cache(maxsize=256)
        def anchored_rate(shared, target, aniso, anchor_index):
            conductivity, unit_diagonal, drift = model(*shared)
            matrix = drift[anchor_index] + aniso * unit_diagonal

            def rho_at_anchor(rate):
                return conductivity.rhozz(matrix, rate)

            ends = [rho_at_anchor(rate) for rate in iso_bounds]
            target = float(np.clip(target, min(ends), max(ends)))
            rate = brentq(lambda value: rho_at_anchor(value) - target, *iso_bounds, xtol=1e-9)
            return rate, target

        def evaluate(shared, target, aniso, i, stage, indices, shape_only=False):
            anchor_index, _ = anchors[i]
            rate, reference = anchored_rate(tuple(shared), target, aniso, anchor_index)
            rho = _curve(model(*shared), rate, aniso, indices, pool)
            at_anchor = zero_points[indices] if anchor_index == zero_index else indices == anchor_index
            rho[at_anchor] = reference
            residual = rho - data[i].ravel()[indices]
            score = residual @ residual
            if shape_only:
                residual -= residual.mean()
                score = residual @ residual + 2 * (reference - target)**2
            parameters, predictions = record(
                i, dict(Tzmultvalue=float(shared[0]), **dict(zip(ratios, shared[1:]))),
                stage, indices, rho, rate, aniso, score,
            )
            return residual, parameters, predictions

        candidates = []
        for tz in np.unique(np.linspace(*tz_bounds, optimizer["tz_points"])):
            if model(tz) is None:
                continue
            loss, guesses = 0., []
            for i, (_, target) in enumerate(anchors):
                def objective(x):
                    return evaluate([tz], target, x[0], i, "coarse", coarse_indices[i], True)[1]["sse"]

                search = differential_evolution(objective, [aniso_bounds], **optimizer["coarse"])
                loss += search.fun
                guesses.extend([target, float(search.x[0])])
            candidates.append((loss, [float(tz), *guesses]))
            save("profile", stage="coarse", Tzmultvalue=float(tz), sse=float(loss))

        rate_limits = []
        for i, (_, target) in enumerate(anchors):
            span = np.ptp(data[i][keep[i]])
            rate_limits.extend([(target - span, target + span), aniso_bounds])

        def refine(start, shared_limits, nshared, steps):
            def full_fit(point, i, stage):
                target, aniso = point[nshared + 2*i:nshared + 2*i + 2]
                return evaluate(point[:nshared], target, aniso, i, stage, full_indices[i])

            return _refine_joint(
                start, shared_limits + rate_limits, len(temperatures), steps, full_fit,
                nshared=nshared, admissible=lambda point: model(*point[:nshared]) is not None,
            )

        refined = [
            refine(start, [tz_bounds], 1, optimizer["joint_steps"])
            for _, start in sorted(candidates)[:optimizer["tz_finalists"]]
        ]
        point, parameters, predictions = min(refined, key=lambda fit: sum(row["sse"] for row in fit[1]))
        fitted_band = dict(band)
        if ratios:
            start = [point[0], *(band[name] for name in ratios), *point[1:]]
            limits = [tz_bounds, *(band_bounds[name] for name in ratios)]
            point, parameters, predictions = refine(start, limits, len(limits), optimizer["joint_steps"])
            fitted_band.update(zip(ratios, map(float, point[1:len(limits)])))

    score = sum(row["sse"] for row in parameters)
    result = dict(
        Tzmultvalue=float(point[0]), band=fitted_band, sse=score, rms=float(np.sqrt(score / keep.sum())),
        nfev=evaluations, points=int(keep.sum()), by_temperature=[
            dict(temperature=temp, rms=float(np.sqrt(row["sse"] / mask.sum())), **row)
            for temp, row, mask in zip(temperatures, parameters, keep)
        ],
    )
    if band_bounds and "T" in band_bounds:
        lo, hi = np.array(band_bounds["T"]) / band["T"]
        for name, (minimum, maximum) in zip(("invtau_iso", "invtau_aniso"), (iso_bounds, aniso_bounds)):
            rates = [row[name] for row in parameters if row[name] > 0]
            if rates:
                lo = max(lo, minimum / min(rates))
                hi = min(hi, maximum / max(rates))
        result["T_interval_eV"] = [float(lo * band["T"]), float(hi * band["T"])]
    return result, predictions


def _refine_joint(start, bounds, ntemps, iterations, evaluate, nshared=1, admissible=None):
    """Use local sensitivities to improve the joint fit within the physical bounds."""
    lower, upper = np.array(bounds).T
    width = upper - lower
    steps = np.r_[5e-6, np.full(nshared - 1, 1e-5), np.tile([0.001, 0.01], ntemps)]
    point = np.clip(start, lower, upper)

    def all_temperatures(p, stage):
        return [evaluate(p, i, stage) for i in range(ntemps)]

    def loss(fit):
        return sum(row[1]["sse"] for row in fit)

    fit = all_temperatures(point, "joint_start")
    damping = np.sqrt(loss(fit)) if nshared > 1 else 0
    for _ in range(iterations):
        residuals = np.concatenate([row[0] for row in fit])
        slices = np.cumsum([0, *(len(row[0]) for row in fit)])
        jac = np.zeros((len(residuals), len(point)))
        for j in np.flatnonzero(width):
            hi, lo = point.copy(), point.copy()
            hi[j] = min(upper[j], point[j] + steps[j])
            lo[j] = max(lower[j], point[j] - steps[j])
            temperature_indices = range(ntemps) if j < nshared else [(j - nshared) // 2]
            if admissible is not None:
                hi = hi if admissible(hi) else point
                lo = lo if admissible(lo) else point
            if hi[j] == lo[j]:
                continue
            for i in temperature_indices:
                high = evaluate(hi, i, "joint_sensitivity")[0] if hi[j] != point[j] else fit[i][0]
                low = evaluate(lo, i, "joint_sensitivity")[0] if lo[j] != point[j] else fit[i][0]
                jac[slices[i]:slices[i+1], j] = (high - low) / (hi[j] - lo[j])

        scaled_jac = jac * width
        if damping:
            scaled_jac = np.vstack((scaled_jac, damping * np.eye(len(point))))
            residuals = np.r_[residuals, np.zeros(len(point))]
        step = np.linalg.lstsq(scaled_jac, residuals, rcond=3e-6)[0] * width
        fractions = (1, 0.5, 0.25, 0.125, 0.0625) if nshared > 1 else (1, 0.5, 0.25, 0.125)
        for fraction in fractions:
            trial = np.clip(point - fraction * step, lower, upper)
            if admissible is not None and not admissible(trial):
                continue
            candidate = all_temperatures(trial, "joint_refinement")
            if loss(candidate) < loss(fit):
                point, fit = trial, candidate
                damping *= 0.6 if fraction == 1 else 1.5
                break
        else:
            if not damping:
                break
            damping *= 3

    _, parameters, predictions = zip(*fit)
    return point, parameters, np.array(predictions)
