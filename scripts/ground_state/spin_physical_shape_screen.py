"""Train-only CV screen for even-even-neighbor deformation feature variants."""
from itertools import product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_shape_adaptive import FIELDS, measurements, scales
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

# The first and second feature are deformation of the even-even nucleus after
# removing or adding one nucleon along the odd coordinate. The third is the
# mean of whichever of those two measured values are available. Also test both
# directional values as separate coordinates.
SUBSETS = ((0,), (1,), (2,), (0, 1))
STRENGTHS = (.75, 2.5, 6.)
EXTRAS = list(product(SUBSETS, STRENGTHS))
SETTINGS = [p for p in PARAMS if p[0] in (2., 5.) and p[1] in (5., 12.)
            and p[2] == .35 and p[4] in (4., 12.)]


def distances(raw, fit, query, subset, strength):
    scaled = scales(raw[:, subset], fit)
    difference = abs(scaled[query, None] - scaled[fit])
    return strength * np.nan_to_num(difference, nan=0.).sum(axis=2) / len(subset)


def train_predictions(x, group, y, raw, train, own, target, repeat):
    count = int(y[train].max()) + 1
    labels = np.eye(count)
    inner = np.random.default_rng(86100 + repeat).permutation(len(own))
    baseline = np.empty((len(PARAMS) * len(SHAPES), len(own), count))
    hits = np.zeros((len(EXTRAS), len(SETTINGS) * len(SHAPES)), dtype=int)
    for fold in np.array_split(inner, 5):
        fit = train[~np.isin(train, own[fold])]
        valid = own[fold]
        args = x[fit], group[fit], labels[y[fit]], x[valid], target
        baseline[:, fold] = list(votes(*args, PARAMS, True))
        for i, (subset, strength) in enumerate(EXTRAS):
            extra = distances(raw, fit, valid, subset, strength)
            predictions = votes(*args, SETTINGS, extra_distance=extra)
            hits[i] += [(prediction == y[valid]).sum() for prediction in predictions]
    _, reference, _ = select(baseline, y[own])
    return hits, reference


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows)
    raw = measurements(rows)
    x = coordinates(rows)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []

    # Only the frozen repeat 1/2 train partitions are used. Holdout rows are
    # deliberately never queried or scored by this exploratory screen.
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
            hits, baseline = train_predictions(x, group, y, raw, train, own, target, repeat)
            for i, ((subset, strength), scores) in enumerate(zip(EXTRAS, hits)):
                setting = int(scores.argmax())
                report.append(dict(
                    repeat=repeat, category=target, extra_id=i,
                    features="+".join(FIELDS[a] for a in subset), strength=strength,
                    setting=setting, cv=scores[setting] / len(own),
                    baseline=baseline / len(own),
                    gain=(scores[setting] - baseline) / len(own),
                    train_rows=len(own), confirmed_only=True,
                    holdout_used=False,
                ))
            print(repeat, target, len(EXTRAS) * len(SETTINGS) * len(SHAPES),
                  "best", int(hits.max()), "baseline", baseline, "rows", len(own), flush=True)

    write_csv("spin_physical_shape_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()
