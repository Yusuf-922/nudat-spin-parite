"""Compare raw and signed-log separation/pairing distance corrections on frozen train folds."""
from itertools import product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import measurements
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

FIELDS = ("separation", "pairing")
SUBSETS = ((0,), (1,), (0, 1))
TRANSFORMS = ("raw", "signed_log")
STRENGTHS = (.75, 2.5, 6.)
# Same compact adaptive grid used for physical distance corrections.
SETTINGS = [p for p in PARAMS if p[0] in (2., 5.) and p[1] in (5., 12.)
            and p[2] == .35 and p[4] in (4., 12.)]
CANDIDATES = tuple(product(TRANSFORMS, SUBSETS, STRENGTHS))


def transformed(raw, mode):
    out = raw.copy()
    out = out[:, :2]
    if mode == "signed_log":
        out = np.sign(out) * np.log1p(np.abs(out))
    return out


def correction(raw, fit, query, target_mask, mode, subset, strength):
    """Pairwise L1 distance after target-group fit-only median/IQR scaling."""
    values = transformed(raw, mode)[:, subset]
    calibration = values[fit[target_mask[fit]]]
    medians = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                        for c in calibration.T])
    iqrs = np.array([np.diff(np.percentile(c[np.isfinite(c)], [25, 75]))[0]
                     if np.isfinite(c).any() else 1. for c in calibration.T])
    scaled = (values - medians) / np.where(iqrs > 0, iqrs, 1.)
    delta = np.abs(scaled[query, None, :] - scaled[fit, :])
    available = np.isfinite(delta)
    total = np.where(available, delta, 0.).sum(axis=2)
    count = available.sum(axis=2)
    return strength * np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    x, raw = coordinates(rows), measurements(rows)[:, :2]
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []

    for repeat in (1, 2):
        parts = {r["row_id"]: r["partition"] for r in splits
                 if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(parts) == set(index)
        train = np.array([i for rid, i in index.items() if parts[rid] == "train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        y = np.full(len(rows), -1, dtype=int)
        y[train] = encoded
        soft = np.eye(len(classes))[encoded]
        for target in GROUPS:
            own = train[group[train] == target]
            order = np.random.default_rng(86100 + repeat).permutation(len(own))
            base = np.empty((len(PARAMS) * len(SHAPES), len(own), len(classes)))
            candidate_scores = np.empty((len(CANDIDATES), len(SETTINGS) * len(SHAPES),
                                         len(own), len(classes)))
            for fold in np.array_split(order, 5):
                valid = own[fold]
                fit = train[~np.isin(train, valid)]
                fit_mask = np.isin(train, fit)
                args = x[fit], group[fit], soft[fit_mask], x[valid], target
                base[:, fold] = list(votes(*args, PARAMS, True))
                target_mask = group == target
                for ci, (mode, subset, strength) in enumerate(CANDIDATES):
                    extra = correction(raw, fit, valid, target_mask, mode, subset, strength)
                    candidate_scores[ci][:, fold, :] = np.asarray(
                        list(votes(*args, SETTINGS, True, extra_distance=extra)))
            # train is assembled in row-index order, as is own; map robustly regardless.
            actual = np.array([encoded[np.flatnonzero(train == i)[0]] for i in own])
            _, baseline_hits, baseline_single = select(base, actual)
            for ci, (mode, subset, strength) in enumerate(CANDIDATES):
                scores = candidate_scores[ci]
                best = int(((scores.argmax(axis=2) == actual[None, :]).sum(axis=1)).argmax())
                hits = int((scores[best].argmax(axis=1) == actual).sum())
                setting, shape = divmod(best, len(SHAPES))
                coverage = [int(np.isfinite(raw[own, j]).sum()) for j in subset]
                report.append(dict(repeat=repeat, category=target, transform=mode,
                                   features="+".join(FIELDS[j] for j in subset), strength=strength,
                                   setting=setting, shape=shape, correct=hits, rows=len(own),
                                   cv_accuracy=hits / len(own), baseline_ensemble=baseline_hits / len(own),
                                   baseline_single=baseline_single / len(own),
                                   gain_vs_ensemble=(hits - baseline_hits) / len(own),
                                   available="+".join(map(str, coverage))))
            print(repeat, target, "signed/raw candidates", len(CANDIDATES),
                  "baseline", baseline_hits, len(own), flush=True)
    write_csv("spin_physical_signed_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()
