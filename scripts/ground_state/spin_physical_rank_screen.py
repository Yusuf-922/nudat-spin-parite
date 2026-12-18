"""Training-only screen of physical measurement distance transforms.

Uses frozen repeats 1 and 2, confirmed rows only, and five-fold CV within the
training partition. It does not inspect or predict outer holdouts.
"""
import csv
from pathlib import Path

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_physical_screen import FIELDS, measurements, scales
from spin_adaptive import SHAPES, votes


def within_group_rank(raw, groups, fit, query=None, query_groups=None):
    """Map each observed value to its empirical CDF within its fit group."""
    query = fit if query is None else query
    query_groups = groups[fit] if query_groups is None else query_groups
    train_out = np.full((len(fit), raw.shape[1]), .5)
    query_out = np.full((len(query), raw.shape[1]), .5)
    for group in np.unique(groups[fit]):
        group_rows = fit[groups[fit] == group]
        q_rows = np.flatnonzero(query_groups == group)
        for col in range(raw.shape[1]):
            vals = raw[group_rows, col]
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                continue
            vals.sort()
            obs = raw[group_rows, col]
            ok = np.isfinite(obs)
            # Mid-ranks preserve ties and put ranks on a comparable 0..1 scale.
            lo = np.searchsorted(vals, obs[ok], side="left")
            hi = np.searchsorted(vals, obs[ok], side="right")
            train_out[np.flatnonzero(groups[fit] == group)[ok], col] = (lo + hi) / (2 * len(vals))
            if len(q_rows):
                qv = raw[query[q_rows], col]
                good = np.isfinite(qv)
                qlo = np.searchsorted(vals, qv[good], side="left")
                qhi = np.searchsorted(vals, qv[good], side="right")
                query_out[q_rows[good], col] = (qlo + qhi) / (2 * len(vals))
    return train_out, query_out


def physical_delta(raw, groups, fit, valid, mode):
    if mode == "iqr":
        zfit = scales(raw[:, :], fit)[fit]
        zvalid = scales(raw[:, :], fit)[valid]
    else:
        zfit, _ = within_group_rank(raw, groups, fit)
        _, zvalid = within_group_rank(raw, groups, fit, valid, groups[valid])
    a, b = np.nan_to_num(zfit, nan=0.), np.nan_to_num(zvalid, nan=0.)
    return np.abs(b[:, None, :] - a[None, :, :]).sum(axis=2) / raw.shape[1]


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    x = coordinates(rows)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    raw = measurements(rows)
    split_rows = read("spin_repeat_10_splits")
    baseline = {(r["repeat"], r["category"]): float(r["ensemble_cv"])
                for r in read("spin_adaptive_ensemble_scores")}
    prior = read("spin_adaptive_screen")
    records = []
    # Reuse the adaptive kernel's strongest configurations from these repeats,
    # then compare a small, fixed physical-weight grid for both transforms.
    for repeat in (1, 2):
        parts = {r["row_id"]: r["partition"] for r in split_rows
                 if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(parts) == set(index)
        train = np.array([i for rid, i in index.items() if parts[rid] == "train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        soft = np.eye(len(classes))[encoded]
        y = np.full(len(x), -1, dtype=int)
        y[train] = encoded
        for target in GROUPS:
            own = train[group[train] == target]
            settings = []
            for rec in prior:
                if rec["repeat"] == str(repeat) and rec["category"] == target:
                    setting = eval(rec["settings"], {"__builtins__": {}}, {})
                    if setting not in settings:
                        settings.append(setting)
            if not settings:
                # Adaptive screening historically selected only EO settings.
                # Reuse the frozen EO setting for OE as a compact kernel probe.
                for rec in prior:
                    if rec["repeat"] == str(repeat) and rec["category"] == "EO":
                        setting = eval(rec["settings"], {"__builtins__": {}}, {})
                        if setting not in settings:
                            settings.append(setting)
            assert settings, (repeat, target)
            outcomes = {(mode, weight, setting, shape): 0
                        for mode in ("iqr", "rank") for weight in (1., 2., 4.)
                        for setting in settings for shape in SHAPES}
            order = np.random.default_rng(86100 + repeat).permutation(own)
            for valid in np.array_split(order, 5):
                fit = train[~np.isin(train, valid)]
                delta = {mode: physical_delta(raw, group, fit, valid, mode)
                         for mode in ("iqr", "rank")}
                # votes needs labels local to fit and a one-hot matrix.
                fit_classes, local = np.unique(truth[fit], return_inverse=True)
                assert np.array_equal(classes, fit_classes)
                onehot = np.eye(len(classes))[local]
                for mode in ("iqr", "rank"):
                    for weight in (1., 2., 4.):
                        predictions = list(votes(
                            x[fit], group[fit], onehot, x[valid], target,
                            settings, extra_distance=weight * delta[mode]))
                        for (setting, shape), pred in zip(
                                ((s, sh) for s in settings for sh in SHAPES), predictions):
                            outcomes[(mode, weight, setting, shape)] += int((pred == y[valid]).sum())
            for (mode, weight, setting, shape), correct in outcomes.items():
                accuracy = correct / len(own)
                records.append(dict(repeat=repeat, category=target, transform=mode,
                                    physical_weight=weight, settings=setting, shape=shape,
                                    cv_correct=correct, training_rows=len(own),
                                    cv_accuracy=accuracy,
                                    ensemble_cv=baseline[str(repeat), target],
                                    gain_vs_ensemble=accuracy - baseline[str(repeat), target]))
            best = max((r for r in records if r["repeat"] == repeat and r["category"] == target),
                       key=lambda r: r["cv_accuracy"])
            print("best", best, flush=True)
    write_csv("spin_physical_rank_screen.csv", records, list(records[0]))


if __name__ == "__main__":
    main()
