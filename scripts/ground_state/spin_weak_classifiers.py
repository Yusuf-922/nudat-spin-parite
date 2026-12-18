"""Compare nonlinear classifiers trained on certain and tentative spin labels."""
import csv
import json
import sys
from itertools import product

import numpy as np

from spin_model import ROOT, write_csv
from spin_transfer import SEEDS, coordinates
from spin_weak import GAPS, candidates

sys.path.insert(0, str(ROOT / "deps"))
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def features(x, groups, mode):
    odd, even = x.T
    proton = groups == "OE"
    if mode == "raw":
        return np.column_stack((odd, even, proton))
    edges = np.r_[0, GAPS, 184, 250]
    index = np.searchsorted(edges, x, side="right")
    return np.column_stack((odd, even, odd-even, proton,
                            x-edges[index-1], edges[index]-x))

def options():
    for mode, tentative, transfer in product(("raw", "shell"), (.25, 1.), (0., .5)):
        for leaf in (1, 3):
            yield mode, tentative, transfer, "forest", leaf, 0
        for c, gamma in product((2, 12), (.1, .7)):
            yield mode, tentative, transfer, "svc", c, gamma

def fit_predict(setting, train_x, y, weights, query_x):
    _, _, _, kind, first, second = setting
    keep = weights > 0
    if kind == "forest":
        model = ExtraTreesClassifier(n_estimators=32, min_samples_leaf=first,
                                     max_features=1., random_state=193)
    else:
        normalizer = StandardScaler().fit(train_x[keep])
        train_x = normalizer.transform(train_x)
        query_x = normalizer.transform(query_x)
        model = SVC(C=first, gamma=second)
    return model.fit(train_x[keep], y[keep], sample_weight=weights[keep]).predict(query_x)

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] in ("EO", "OE")]
    train = [r for r in rows if r["split"] == "train" and candidates(r)]
    test = [r for r in rows if r["split"] == "test" and r["spin"]]
    groups = np.array([r["category"] for r in train])
    query_groups = np.array([r["category"] for r in test])
    raw = coordinates(train)
    query = coordinates(test)
    x = {mode: features(raw, groups, mode) for mode in ("raw", "shell")}
    q = {mode: features(query, query_groups, mode) for mode in ("raw", "shell")}
    parent = np.repeat(np.arange(len(train)), [len(candidates(r)) for r in train])
    labels = np.array([label for r in train for label in candidates(r)])
    counts = np.bincount(parent)
    weak = np.array([not r["spin"] for r in train])
    settings = list(options())
    metrics, predictions = {}, []
    for group, threshold in (("EO", .716), ("OE", .793)):
        indices = np.flatnonzero((groups == group) & ~weak)
        def weights(option):
            _, tentative, transfer, *_ = option
            return (np.where(weak, tentative, 1.) * np.where(groups == group, 1., transfer)
                    / counts)[parent]
        truth = np.array([r["spin"] for r in train])
        hits = np.zeros(len(settings), dtype=int)
        for seed in SEEDS:
            for fold in np.array_split(np.random.default_rng(seed).permutation(indices), 5):
                keep = ~np.isin(parent, fold)
                for i, option in enumerate(settings):
                    matrix = x[option[0]]
                    result = fit_predict(option, matrix[parent[keep]], labels[keep],
                                         weights(option)[keep], matrix[fold])
                    hits[i] += (result == truth[fold]).sum()
        best = int(hits.argmax())
        option = settings[best]
        subset = [r for r in test if r["category"] == group]
        predicted = fit_predict(option, x[option[0]][parent], labels, weights(option),
                                q[option[0]][query_groups == group])
        evaluated = [dict(row, predicted_spin=label, correct=int(label == row["spin"]))
                     for row, label in zip(subset, predicted)]
        predictions.extend(evaluated)
        correct = sum(row["correct"] for row in evaluated)
        metrics[group] = dict(configurations=len(settings), selected=option,
                              cv_accuracy=hits[best] / (len(SEEDS) * len(indices)),
                              correct=correct, test_rows=len(subset), accuracy=correct / len(subset),
                              reference=threshold, exceeds_reference=correct / len(subset) > threshold)
        print(group, metrics[group], flush=True)
    write_csv("spin_weak_classifiers_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_weak_classifiers_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
