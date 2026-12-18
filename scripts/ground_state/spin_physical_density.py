"""Screen reliability weighted measured-input distances on frozen spin CV splits."""
from itertools import combinations, product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import FIELDS, measurements, scales
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

# Pairwise measured distance is discounted when either nucleus has sparse inputs.
# This lets reliable measurements steer local votes without treating missing
# measurements as exact matches. The kernel's existing nearest-neighbor scales
# continue to set the locality from the full physical/shell distance.
SUBSETS = [s for n in (2, 4) for s in combinations(range(4), n)]
STRENGTHS = (.5, 1.0, 2.0, 3.0)
SETTINGS = [p for p in PARAMS if p[0] in (2., 5.) and p[1] in (5., 12.)
            and p[2] == .35 and p[4] in (4., 12.)]


def reliability_distance(raw, fit, query, subset, strength):
    z = scales(raw[:, subset], fit)
    q, t = z[query], z[fit]
    shared = np.isfinite(q[:, None, :]) & np.isfinite(t[None, :, :])
    count = shared.sum(axis=2)
    diff = np.where(shared, abs(q[:, None, :] - t[None, :, :]), 0.)
    mean = np.divide(diff.sum(axis=2), count, out=np.zeros_like(count, dtype=float), where=count > 0)
    coverage = count / len(subset)
    return strength * mean * coverage


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows)
    raw, x = measurements(rows), coordinates(rows)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    reference = {(r["repeat"], r["category"]): r for r in read("spin_adaptive_ensemble_scores")}
    report = []
    for repeat in (1, 2):
        part = {r["row_id"]: r["partition"] for r in splits
                if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(part) == set(index)
        train = np.array([i for rid, i in index.items() if part[rid] == "train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        y = np.full(len(rows), -1)
        y[train] = encoded
        for target in GROUPS:
            own = train[group[train] == target]
            order = np.random.default_rng(86100 + repeat).permutation(own)
            candidates = list(product(SUBSETS, STRENGTHS))
            hits = np.zeros((len(candidates), len(SETTINGS) * len(SHAPES)), dtype=int)
            for fold in np.array_split(order, 5):
                fit = train[~np.isin(train, fold)]
                onehot = np.eye(len(classes))[y[fit]]
                for i, (subset, strength) in enumerate(candidates):
                    extra = reliability_distance(raw, fit, fold, subset, strength)
                    pred = votes(x[fit], group[fit], onehot, x[fold], target,
                                 SETTINGS, extra_distance=extra)
                    hits[i] += [(p == y[fold]).sum() for p in pred]
            ref = float(reference[str(repeat), target]["ensemble_cv"])
            for i, (subset, strength) in enumerate(candidates):
                best = int(hits[i].argmax())
                correct = int(hits[i, best])
                setting, shape = divmod(best, len(SHAPES))
                report.append(dict(repeat=repeat, category=target,
                                   features="+".join(FIELDS[k] for k in subset),
                                   strength=strength, setting=setting, shape=shape,
                                   correct=correct, rows=len(own), cv_accuracy=correct / len(own),
                                   ensemble_cv=ref, gain=(correct / len(own)) - ref))
            print(repeat, target, "best", int(hits.max()), len(own), "baseline", ref, flush=True)
    write_csv("spin_physical_density_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()
