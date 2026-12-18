"""Nested training-fold screen of physical corrections to adaptive shell voting."""
from itertools import combinations, product

import numpy as np

from spin_adaptive import votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import FIELDS, measurements, scales
from scipy.optimize import minimize
from scipy.special import logsumexp
from spin_transfer import coordinates
from spin_valence_screen import PARAMS


def tilt(logp, design, labels, query_logp, query_design, ridge):
    count = logp.shape[1]
    rows = np.arange(len(labels))

    def loss(flat):
        coef = flat.reshape(design.shape[1], count)
        score = logp + design @ coef
        log_prob = score - logsumexp(score, axis=1, keepdims=True)
        prob = np.exp(log_prob)
        prob[rows, labels] -= 1
        value = -log_prob[rows, labels].sum() + ridge * np.square(coef).sum() / 2
        grad = design.T @ prob + ridge * coef
        return value, grad.ravel()

    opt = minimize(loss, np.zeros(design.shape[1] * count), jac=True, method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    return (query_logp + query_design @ opt.x.reshape(design.shape[1], count)).argmax(axis=1)


def run(x, group, truth, raw, train, target, repeat):
    _, y = np.unique(truth[train], return_inverse=True)
    labels = np.eye(y.max() + 1)[y]
    x, group, raw = x[train], group[train], raw[train]
    own = np.flatnonzero(group == target)
    folds = np.array_split(np.random.default_rng(86100 + repeat).permutation(own), 5)

    def predict(excluded, valid, options=PARAMS):
        fit = ~np.isin(np.arange(len(train)), excluded)
        return np.array(list(votes(x[fit], group[fit], labels[fit], x[valid],
                                   target, options, True)), dtype=np.float32)

    subsets = [()] + [tuple(s) for k in (1, 2, 4) for s in combinations(range(4), k)]
    settings = list(product(subsets, ("linear", "hinge"), (3., 15., 60.)))
    settings = [s for s in settings if s[0] or s[1] == "linear"]
    hits = np.zeros(len(settings), dtype=int)
    outer_probs = [predict(f, f) for f in folds]
    pair_probs = {}
    for i, j in combinations(range(5), 2):
        valid = np.r_[folds[i], folds[j]]
        p = predict(valid, valid)
        pair_probs[i, j], pair_probs[j, i] = np.split(p, [len(folds[i])], axis=1)

    nested = 0
    for i, query in enumerate(folds):
        fit = np.concatenate([f for j, f in enumerate(folds) if j != i])
        oof = np.concatenate([pair_probs[j, i] for j in range(5) if j != i], axis=1)
        chosen, _, _ = select(oof, y[fit])
        base_train = oof[chosen].mean(axis=0)
        base_query = outer_probs[i][chosen].mean(axis=0)
        nested += int((base_query.argmax(axis=1) == y[query]).sum())
        log_train = np.log(np.maximum(base_train, .001))
        log_query = np.log(np.maximum(base_query, .001))
        feature = np.nan_to_num(scales(raw, fit), nan=0.)
        for k, (subset, basis, ridge) in enumerate(settings):
            columns = feature[:, subset]
            if basis == "hinge":
                columns = np.column_stack([np.maximum(columns, 0), np.minimum(columns, 0)])
            design = np.column_stack([np.ones(len(train)), columns])
            guess = tilt(log_train, design[fit], y[fit], log_query, design[query], ridge)
            hits[k] += int((guess == y[query]).sum())
    _, reference, _ = select(np.concatenate(outer_probs, axis=1), y[np.concatenate(folds)])
    return [dict(repeat=repeat, category=target, features="+".join(FIELDS[i] for i in subset),
                 basis=basis, ridge=ridge, correct=int(h), rows=len(own), baseline_nested=nested,
                 baseline_screen=reference, accuracy=h/len(own), gain=(h-nested)/len(own))
            for (subset, basis, ridge), h in zip(settings, hits)]


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    x = coordinates(rows)
    raw = measurements(rows)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []
    for repeat in (1, 2):
        partition = {r["row_id"]: r["partition"] for r in splits
                     if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(index) == set(partition)
        train = np.array([i for row, i in index.items() if partition[row] == "train"])
        for target in GROUPS:
            result = run(x, group, truth, raw, train, target, repeat)
            report.extend(result)
            print(max(result, key=lambda r: r["correct"]), flush=True)
    write_csv("spin_physical_stack_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()

