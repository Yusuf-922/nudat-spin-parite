"""Ablate tentative labels and compare predictions with NuDat spin candidates."""
import json
from collections import Counter

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_nested_75 import BLENDS, FORESTS, KERNELS, SEED, forest, neighborhood
from spin_transfer import coordinates
from spin_weak import candidates
from spin_weak_classifiers import features
from sklearn.tree import DecisionTreeClassifier

KERNEL_OPTIONS = [k for k in KERNELS if k[-1] == 1.]
FOREST_OPTIONS = [f for f in FORESTS if f[-1] == 1.]

def fit_predict(x, matrices, cross, y, train, query, seed):
    assert (y[train] >= 0).all()
    assert not np.intersect1d(train, query).size
    nclasses = int(y[train].max()) + 1
    soft = np.zeros((len(y), nclasses))
    soft[train, y[train]] = 1
    certain = np.zeros(len(y), dtype=bool)
    eligible = train[~cross[train]]
    kernel_oof = np.empty((len(KERNEL_OPTIONS), len(eligible), nclasses))
    forest_oof = np.empty((len(FOREST_OPTIONS), len(eligible), nclasses))

    def kernel(fit, predict, config):
        return neighborhood(x[fit], x[predict], cross[fit], soft[fit], certain[fit], config)

    def trees(fit, predict, config):
        return forest(matrices[config[0]], soft, certain, cross, fit, predict, config)

    for fold in np.array_split(np.random.default_rng(seed).permutation(len(eligible)), 4):
        valid = eligible[fold]
        fit = train[~np.isin(train, valid)]
        for i, config in enumerate(KERNEL_OPTIONS):
            kernel_oof[i, fold] = kernel(fit, valid, config)
        for i, config in enumerate(FOREST_OPTIONS):
            forest_oof[i, fold] = trees(fit, valid, config)
    actual = y[eligible]
    k = int((kernel_oof.argmax(axis=2) == actual).sum(axis=1).argmax())
    f = int((forest_oof.argmax(axis=2) == actual).sum(axis=1).argmax())
    hits = [int((((1-w)*kernel_oof[k] + w*forest_oof[f]).argmax(axis=1) == actual).sum())
            for w in BLENDS]
    weight = BLENDS[int(np.argmax(hits))]
    result = (1-weight)*kernel(train, query, KERNEL_OPTIONS[k])
    if weight:
        result += weight*trees(train, query, FOREST_OPTIONS[f])
    return result.argmax(axis=1), dict(kernel=KERNEL_OPTIONS[k], forest=FOREST_OPTIONS[f],
                                         forest_weight=weight, inner_correct=max(hits),
                                         inner_rows=len(eligible))

def main():
    rows = read("spin_nested_75_split")
    prior = {r["row_id"]: r for r in read("spin_nested_75_predictions")}
    x = coordinates(rows)
    keys = [(r["z"], r["n"]) for r in rows]
    assert len(set(keys)) == len(keys)
    groups = np.array([r["category"] for r in rows])
    folds = np.array([int(r["outer_fold"]) for r in rows])
    # Predefine the odd-A spin label space from half-integer values.
    confirmed = np.array([int(r["spin"].split("/")[0]) if r["spin"] else -1 for r in rows])
    certain = confirmed >= 0
    matrices = {mode: features(x, groups, mode) for mode in ("raw", "shell")}
    comparisons, checks, metrics = [], [], {}
    for group in GROUPS:
        cross = groups != group
        fold_results = []
        for fold in range(4):
            train = np.flatnonzero((folds != fold) & certain)
            query = np.flatnonzero((folds == fold) & ~cross & certain)
            prediction, selection = fit_predict(x, matrices, cross, confirmed, train, query, SEED+fold)
            for i, spin in zip(query, prediction):
                row = rows[i]
                before = prior[row["row_id"]]
                assert before["outer_fold"] == row["outer_fold"]
                comparisons.append(dict(row, predicted_spin=f"{spin}/2",
                                        correct=int(spin == confirmed[i]),
                                        previous_prediction=before["predicted_spin"],
                                        previous_correct=int(before["correct"])))
            fold_results.append(dict(fold=fold, correct=int((prediction == confirmed[query]).sum()),
                                     total=len(query), **selection))

        train = np.flatnonzero(certain)
        query = np.flatnonzero(~certain & ~cross)
        guess, selection = fit_predict(x, matrices, cross, confirmed, train, query, SEED)
        wen = DecisionTreeClassifier(criterion="gini", max_depth=11, random_state=193)
        same = certain & ~cross
        wen.fit(x[same], confirmed[same])
        wen_guess = wen.predict(x[query])
        majority = Counter(confirmed[same]).most_common(1)[0][0]
        group_checks = []
        for i, ours, baseline in zip(query, guess, wen_guess):
            row = rows[i]
            allowed = candidates(row)
            prediction = f"{ours}/2"
            group_checks.append(dict(row, candidates=" | ".join(allowed), candidate_count=len(allowed),
                                     predicted_spin=prediction, in_candidates=int(prediction in allowed),
                                     wen_prediction=f"{baseline}/2", wen_in_candidates=int(f"{baseline}/2" in allowed),
                                     majority_in_candidates=int(f"{majority}/2" in allowed)))
        checks.extend(group_checks)
        def counts(items):
            return dict(total=len(items), matches=sum(r["in_candidates"] for r in items),
                        wen_matches=sum(r["wen_in_candidates"] for r in items),
                        majority_matches=sum(r["majority_in_candidates"] for r in items))
        metrics[group] = dict(confirmed_training_own=int(same.sum()), confirmed_training_total=len(train),
                              confirmed_cv_correct=sum(f["correct"] for f in fold_results),
                              confirmed_cv_total=sum(f["total"] for f in fold_results), folds=fold_results,
                              candidate_agreement=counts(group_checks),
                              single_candidate=counts([r for r in group_checks if r["candidate_count"] == 1]),
                              multiple_candidates=counts([r for r in group_checks if r["candidate_count"] > 1]),
                              candidate_model=selection)
        print(group, metrics[group], flush=True)
    write_csv("spin_confirmed_cv_predictions.csv", comparisons, list(comparisons[0]))
    write_csv("spin_confirmed_candidate_predictions.csv", checks, list(checks[0]))
    (ROOT / "spin_confirmed_metrics.json").write_text(json.dumps(metrics, indent=2)+"\n",
                                                     encoding="utf-8")

if __name__ == "__main__":
    main()
