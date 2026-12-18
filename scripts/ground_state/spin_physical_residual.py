"""Screen geometry-detrended measurements in adaptive spin distances."""
from itertools import product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_adaptive import SETTINGS
from spin_physical_screen import FIELDS, measurements, scales
from spin_transfer import coordinates
from spin_valence_screen import PARAMS, structure

SUBSETS = [(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2, 3)]
WIDTHS = (1., 2.)
STRENGTHS = (.75, 2.5, 6.)
EXTRAS = list(product(WIDTHS, SUBSETS, STRENGTHS))


def residuals(raw, geometry, groups, fit, width):
    """Predict each measurement from same-parity fold-training observations."""
    result = np.full_like(raw, np.nan)
    for group in GROUPS:
        own = np.flatnonzero(groups == group)
        for column in range(raw.shape[1]):
            measured = fit[(groups[fit] == group) & np.isfinite(raw[fit, column])]
            if len(measured) < 2:
                continue
            squared = np.square(geometry[own, None] - geometry[measured]).sum(axis=2)
            log_weights = -squared / (2 * width**2)
            log_weights[own[:, None] == measured] = -np.inf
            weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
            expected = (weights @ raw[measured, column]) / weights.sum(axis=1)
            result[own, column] = raw[own, column] - expected
    return scales(result, fit)


def run_group(x, geometry, groups, raw, train, y, target, repeat):
    labels = np.eye(y.max() + 1)[y]
    own = np.flatnonzero(groups[train] == target)
    order = np.random.default_rng(86100 + repeat).permutation(len(own))
    baseline = np.empty((len(PARAMS) * len(SHAPES), len(own), labels.shape[1]))
    hits = np.zeros((len(EXTRAS), len(SETTINGS) * len(SHAPES)), dtype=int)
    for fold in np.array_split(order, 5):
        valid = own[fold]
        keep = ~np.isin(np.arange(len(train)), valid)
        fit, query = train[keep], train[valid]
        args = x[fit], groups[fit], labels[keep], x[query], target
        baseline[:, fold] = list(votes(*args, PARAMS, True))
        differences = {}
        for width in WIDTHS:
            scaled = residuals(raw, geometry, groups, fit, width)
            difference = np.abs(scaled[query, None] - scaled[fit])
            differences[width] = np.nan_to_num(difference, nan=0.)
        for i, (width, subset, strength) in enumerate(EXTRAS):
            distance = strength * differences[width][:, :, subset].mean(axis=2)
            hits[i] += [(p == y[valid]).sum()
                        for p in votes(*args, SETTINGS, extra_distance=distance)]
    _, ensemble, single = select(baseline, y[own])
    matched = np.concatenate([
        baseline[PARAMS.index(setting) * len(SHAPES):(PARAMS.index(setting) + 1) * len(SHAPES)]
        for setting in SETTINGS
    ])
    matched_hits = (matched.argmax(axis=2) == y[own]).sum(axis=1)
    report = []
    for i, (width, subset, strength) in enumerate(EXTRAS):
        best = int(hits[i].argmax())
        correct = int(hits[i, best])
        report.append(dict(repeat=repeat, category=target, width=width,
                           features="+".join(FIELDS[c] for c in subset), strength=strength,
                           setting=best, cv_correct=correct, cv_rows=len(own), cv=correct / len(own),
                           baseline_ensemble=ensemble / len(own), baseline_single=single / len(own),
                           baseline_matched=int(matched_hits.max()) / len(own),
                           baseline_same_setting=int(matched_hits[best]) / len(own),
                           gain=(correct - ensemble) / len(own),
                           gain_matched=(correct - int(matched_hits.max())) / len(own),
                           gain_same_setting=(correct - int(matched_hits[best])) / len(own)))
    return report


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows)
    x = coordinates(rows)
    _, fill, _, _ = structure(x)
    geometry = np.column_stack((x / 12, fill / .35))
    raw = measurements(rows)
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []
    for repeat in (1, 2):
        parts = {r["row_id"]: r["partition"] for r in splits
                 if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(parts) == set(index)
        train = np.array([i for rid, i in index.items() if parts[rid] == "train"])
        _, y = np.unique([rows[i]["spin"] for i in train], return_inverse=True)
        for target in GROUPS:
            results = run_group(x, geometry, groups, raw, train, y, target, repeat)
            report.extend(results)
            print(max(results, key=lambda row: row["cv_correct"]), flush=True)
    write_csv("spin_physical_residual_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()
