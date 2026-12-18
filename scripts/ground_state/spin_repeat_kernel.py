"""Compare spin models using the existing ten confirmed-label holdouts."""
import json
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_transfer import coordinates

SHELLS = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184, 250])
OPTIONS = list(product((1., 2., 4., 8.), (1., 2.5, 6., 15.),
                       (0., 3., 9.), (0., .25, .7), (1., 2.)))
VOTE_SIZES = (1, 5, 15, 40)

def distributions(x, y, group, q, target):
    delta = np.abs(q[:, None] - x)
    shell = np.searchsorted(SHELLS, x, side="right")
    query_shell = np.searchsorted(SHELLS, q, side="right")
    crossings = abs(query_shell[:, None] - shell)
    different = group != target
    for width, ratio, barrier, transfer, exponent in OPTIONS:
        distance = ratio * delta[:, :, 0] + delta[:, :, 1]
        distance += barrier * (ratio * crossings[:, :, 0] + crossings[:, :, 1])
        with np.errstate(divide="ignore"):
            log_weight = -(distance / width) ** exponent + np.log(np.where(different, transfer, 1.))
        weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
        yield (weight @ y) / weight.sum(axis=1, keepdims=True)

def fit_predict(x, group, truth, train, test, target, seed):
    classes, labels = np.unique(truth[train], return_inverse=True)
    soft = np.eye(len(classes))[labels]
    eligible = np.flatnonzero(group[train] == target)
    hits = np.zeros(len(OPTIONS), dtype=int)
    log_loss = np.zeros(len(OPTIONS))
    folds = []
    for offset in (0, 1):
        order = np.random.default_rng(seed + offset).permutation(eligible)
        for valid in np.array_split(order, 5):
            fit = ~np.isin(np.arange(len(train)), valid)
            votes = np.array(list(distributions(x[train[fit]], soft[fit], group[train[fit]],
                                                x[train[valid]], target)))
            actual = labels[valid]
            hits += (votes.argmax(axis=2) == actual).sum(axis=1)
            log_loss -= np.log(np.maximum(votes[:, np.arange(len(valid)), actual], 1e-8)).sum(axis=1)
            folds.append((votes, actual))
    order = np.lexsort((log_loss, -hits))
    best = max(VOTE_SIZES, key=lambda n: sum(
        (p[order[:n]].mean(axis=0).argmax(axis=1) == actual).sum() for p, actual in folds))
    settings = order[:best]
    selected = set(settings.tolist())
    out = {i: p for i, p in enumerate(distributions(x[train], soft, group[train], x[test], target))
           if i in selected}
    return classes[sum(out.values()).argmax(axis=1)], [OPTIONS[i] for i in settings]

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    assert len(rows) == len({(r["z"], r["n"]) for r in rows})
    lookup = {r["row_id"]: i for i, r in enumerate(rows)}
    x = coordinates(rows)
    truth = np.array([r["spin"] for r in rows])
    group = np.array([r["category"] for r in rows])
    split = read("spin_repeat_10_splits")
    results, predictions, settings = [], [], []
    for repeat in range(1, 11):
        assigned = [(lookup[r["row_id"]], r["partition"]) for r in split
                    if int(r["repeat"]) == repeat and r["tentative"] == "0"]
        assert {i for i, _ in assigned} == set(range(len(rows)))
        train = np.array([i for i, s in assigned if s == "train"])
        test = np.array([i for i, s in assigned if s == "holdout"])
        assert not np.intersect1d(train, test).size
        for target in GROUPS:
            query = test[group[test] == target]
            guess, options = fit_predict(x, group, truth, train, query, target, 86100 + repeat)
            correct = int((guess == truth[query]).sum())
            result = dict(repeat=repeat, category=target, test_rows=len(query),
                          correct=correct, accuracy=correct / len(query))
            results.append(result)
            settings.append(dict(repeat=repeat, category=target, options=options))
            predictions.extend(dict(repeat=repeat, category=target, row_id=rows[i]["row_id"],
                                    actual_spin=truth[i], predicted_spin=p)
                               for i, p in zip(query, guess))
            print(result, flush=True)
    write_csv("spin_repeat_kernel_scores.csv", results, list(results[0]))
    write_csv("spin_repeat_kernel_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_repeat_kernel_settings.json").write_text(json.dumps(settings, indent=2)+"\n",
                                                          encoding="utf-8")

if __name__ == "__main__":
    main()
