"""Screen local energy-scale ratios and mass-trend residuals as spin-kernel corrections.

Uses only confirmed-spin rows in frozen repeat 1/2 training partitions.  No holdout
rows are queried.  Measured separation, pairing, and first-excitation energies are
represented on a log scale; pairwise log differences correspond to energy ratios.
The residual variant removes a train-fitted linear trend against log mass first.
"""
from itertools import combinations, product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import FIELDS, measurements
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

ENERGY_FIELDS = (0, 1, 2)  # separation, pairing, excitation
SUBSETS = ((0,), (1,), (2,), (0, 1, 2))
STRENGTHS = (0.5, 1.5, 3.0)
MODES = ("ratio", "residual")
SETTINGS = [p for p in PARAMS if p in (
    (2., 5., .35, 0., 12., "both"),
    (5., 5., .35, 0., 12., "both"),
)]


def log_energy(raw):
    """Convert measured keV values to log energy, preserving missing values."""
    result = np.full((len(raw), 3), np.nan)
    for j in range(3):
        values = raw[:, j]
        # Excitation is already log1p(E) in spin_physical_screen.measurements.
        if j == 2:
            result[:, j] = values
        else:
            valid = np.isfinite(values) & (values > 0)
            result[valid, j] = np.log1p(values[valid])
    return result


def transform(raw, mass, fit, query, subset, mode):
    """Return an IQR-scaled energy fingerprint with train-only fit statistics."""
    values = raw[:, subset].copy()
    if mode == "residual":
        log_mass = np.log(np.maximum(mass, 1.))
        for col in range(values.shape[1]):
            valid = fit[np.isfinite(values[fit, col])]
            if len(valid) >= 2:
                design = np.column_stack((np.ones(len(valid)), log_mass[valid]))
                coef = np.linalg.lstsq(design, values[valid, col], rcond=None)[0]
                values[:, col] -= coef[0] + coef[1] * log_mass
    center = np.zeros(values.shape[1])
    scale = np.ones(values.shape[1])
    for col in range(values.shape[1]):
        observed = values[fit, col]
        observed = observed[np.isfinite(observed)]
        if len(observed):
            q25, med, q75 = np.percentile(observed, [25, 50, 75])
            center[col] = med
            scale[col] = q75 - q25 if q75 > q25 else 1.
    return (values - center) / scale


def pair_distance(scaled, fit, query, strength):
    q, t = scaled[query], scaled[fit]
    shared = np.isfinite(q[:, None, :]) & np.isfinite(t[None, :, :])
    count = shared.sum(axis=2)
    diff = np.where(shared, np.abs(q[:, None, :] - t[None, :, :]), 0.)
    return strength * np.divide(diff.sum(axis=2), count,
                                out=np.zeros_like(count, dtype=float), where=count > 0)


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows)
    x = coordinates(rows)
    raw = log_energy(measurements(rows))
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    mass = np.array([int(r["z"]) + int(r["n"]) for r in rows], dtype=float)
    splits = read("spin_repeat_10_splits")
    reference = {(r["repeat"], r["category"]): r
                 for r in read("spin_adaptive_ensemble_scores")}
    report = []

    for repeat in (1, 2):
        part = {r["row_id"]: r["partition"] for r in splits
                if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(part) == set(index)
        train = np.array([i for rid, i in index.items() if part[rid] == "train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        y = np.full(len(rows), -1, dtype=int)
        y[train] = encoded
        for target in GROUPS:
            own = train[group[train] == target]
            order = np.random.default_rng(86100 + repeat).permutation(own)
            configs = list(product(SUBSETS, MODES, STRENGTHS))
            hits = np.zeros((len(configs), len(SETTINGS) * len(SHAPES)), dtype=int)
            for fold in np.array_split(order, 5):
                fit = train[~np.isin(train, fold)]
                onehot = np.eye(len(classes))[y[fit]]
                for ci, (subset, mode, strength) in enumerate(configs):
                    scaled = transform(raw, mass, fit, fold, subset, mode)
                    extra = pair_distance(scaled, fit, fold, strength)
                    predictions = votes(x[fit], group[fit], onehot, x[fold], target,
                                        SETTINGS, extra_distance=extra)
                    hits[ci] += [(prediction == y[fold]).sum() for prediction in predictions]
            ref = float(reference[str(repeat), target]["ensemble_cv"])
            for (subset, mode, strength), scores in zip(configs, hits):
                best = int(scores.argmax())
                correct = int(scores[best])
                setting, shape = divmod(best, len(SHAPES))
                report.append(dict(
                    repeat=repeat, category=target,
                    features="+".join(FIELDS[k] for k in subset),
                    energy_transform=mode, strength=strength, setting=setting, shape=shape,
                    correct=correct, rows=len(own), cv_accuracy=correct / len(own),
                    ensemble_cv=ref, gain=correct / len(own) - ref,
                    confirmed_only=True, holdout_used=False,
                ))
            print(repeat, target, len(configs) * len(SETTINGS) * len(SHAPES),
                  "best", int(hits.max()), "baseline", ref, "rows", len(own), flush=True)

    write_csv("spin_physical_energy_scale_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()
