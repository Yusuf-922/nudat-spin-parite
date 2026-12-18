"""Evaluate odd-A spin using nested cross-validation with 75% outer training."""
import json
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_transfer import coordinates
from spin_weak import candidates
from spin_weak_classifiers import ExtraTreesClassifier, features

SEED = 50317
KERNELS = list(product((2., 5., 10.), (1., 3., 8.), (0., 8.), (.0, .35), (.5, 1.)))
FORESTS = list(product(("raw", "shell"), (1, 2, 4), (0., .35), (.5, 1.)))
BLENDS = (0., .25, .5, .75, 1.)

def neighborhood(x, query, cross, soft, weak, config):
    width, ratio, barrier, transfer, confidence = config
    gap = np.abs(query[:, None, :] - x)
    shell = np.array([2, 8, 20, 28, 50, 82, 126])
    crossing = np.abs(np.searchsorted(shell, query[:, :1]) - np.searchsorted(shell, x[:, 0]))
    with np.errstate(divide="ignore"):
        log_weight = -(gap @ np.array([ratio, 1.]) + barrier * crossing) / width
        log_weight += np.log(np.where(cross, transfer, 1.) * np.where(weak, confidence, 1.))
    weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    return (weight @ soft) / weight.sum(axis=1, keepdims=True)

def forest(matrix, soft, weak, cross, train, query, config):
    _, leaf, transfer, confidence = config
    rows, labels = np.nonzero(soft[train])
    weights = soft[train][rows, labels] * np.where(weak[train][rows], confidence, 1.)
    weights *= np.where(cross[train][rows], transfer, 1.)
    use = weights > 0
    model = ExtraTreesClassifier(n_estimators=48, min_samples_leaf=leaf,
                                 random_state=193, max_features=1.)
    model.fit(matrix[train][rows[use]], labels[use], sample_weight=weights[use])
    probabilities = np.zeros((len(query), soft.shape[1]))
    probabilities[:, model.classes_] = model.predict_proba(matrix[query])
    return probabilities

def main():
    rows = [row for row in read("labels") if row["category"] in GROUPS and candidates(row)]
    x = coordinates(rows)
    groups = np.array([r["category"] for r in rows])
    weak = np.array([not r["spin"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    matrix = {name: features(x, groups, name) for name in ("raw", "shell")}
    rng = np.random.default_rng(SEED)
    outer = np.empty(len(rows), dtype=int)
    for group in GROUPS:
        for label_type in (False, True):
            indices = np.flatnonzero((groups == group) & (weak == label_type))
            for fold, subset in enumerate(np.array_split(rng.permutation(indices), 4)):
                outer[subset] = fold
    predictions, metrics = [], {}
    for group, (_, threshold) in GROUPS.items():
        cross = groups != group
        scores = []
        for fold in range(4):
            train = np.flatnonzero(outer != fold)
            query = np.flatnonzero((outer == fold) & ~cross & ~weak)
            eligible = train[~cross[train] & ~weak[train]]
            classes = np.array(sorted({label for i in train for label in candidates(rows[i])}))
            soft = np.zeros((len(rows), len(classes)))
            soft[train] = [np.isin(classes, candidates(rows[i])) for i in train]
            soft[train] /= soft[train].sum(axis=1, keepdims=True)
            y = soft.argmax(axis=1)
            oof_kernel = np.empty((len(KERNELS), len(eligible), len(classes)))
            oof_forest = np.empty((len(FORESTS), len(eligible), len(classes)))
            for inner in np.array_split(np.random.default_rng(SEED + fold).permutation(len(eligible)), 4):
                valid = eligible[inner]
                fit = train[~np.isin(train, valid)]
                for i, config in enumerate(KERNELS):
                    oof_kernel[i, inner] = neighborhood(x[fit], x[valid], cross[fit],
                                                        soft[fit], weak[fit], config)
                for i, config in enumerate(FORESTS):
                    oof_forest[i, inner] = forest(matrix[config[0]], soft, weak, cross,
                                                  fit, valid, config)
            k = int((oof_kernel.argmax(axis=2) == y[eligible]).sum(axis=1).argmax())
            f = int((oof_forest.argmax(axis=2) == y[eligible]).sum(axis=1).argmax())
            votes = [(1-w)*oof_kernel[k] + w*oof_forest[f] for w in BLENDS]
            inner_hits = [int((p.argmax(axis=1) == y[eligible]).sum()) for p in votes]
            weight = BLENDS[int(np.argmax(inner_hits))]
            result = (1-weight)*neighborhood(x[train], x[query], cross[train], soft[train],
                                               weak[train], KERNELS[k])
            if weight:
                result += weight*forest(matrix[FORESTS[f][0]], soft, weak, cross,
                                        train, query, FORESTS[f])
            guess = classes[result.argmax(axis=1)]
            correct = int((guess == truth[query]).sum())
            scores.append(dict(fold=fold, confirmed_train=len(eligible), test_rows=len(query),
                               correct=correct, accuracy=correct/len(query),
                               inner_cv_accuracy=max(inner_hits)/len(eligible),
                               kernel=KERNELS[k], forest=FORESTS[f], forest_weight=weight))
            predictions.extend(dict(rows[i], outer_fold=fold, predicted_spin=label,
                                    correct=int(label == rows[i]["spin"]))
                               for i, label in zip(query, guess))
            print(group, scores[-1], flush=True)
        total = sum(f["test_rows"] for f in scores)
        hits = sum(f["correct"] for f in scores)
        metrics[group] = dict(correct=hits, test_rows=total, accuracy=hits/total,
                              reference=threshold, exceeds_reference=hits/total > threshold,
                              folds=scores)
    write_csv("spin_nested_75_predictions.csv", predictions, list(predictions[0]))
    split = [dict(row, outer_fold=int(fold)) for row, fold in zip(rows, outer)]
    write_csv("spin_nested_75_split.csv", split, list(split[0]))
    (ROOT / "spin_nested_75_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                      encoding="utf-8")
    print({g: m["accuracy"] for g, m in metrics.items()}, flush=True)

if __name__ == "__main__":
    main()

