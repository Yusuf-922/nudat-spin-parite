"""Evaluate tree and support-vector spin models on matched ten holdouts."""
import sys

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_transfer import coordinates
from spin_weak_classifiers import features

sys.path.insert(0, str(ROOT / "deps"))
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

def options():
    for mode in ("raw", "shell", "valence"):
        for leaf in (1, 2, 4):
            yield mode, ("extra", leaf)
            yield mode, ("random", leaf)
            yield mode, ("tree", leaf)
        for cost, gamma in ((3,.3),(15,.3),(15,1.),(50,1.)):
            yield mode, ("svc", cost, gamma)

def fit_predict(data, truth, train, test, option):
    kind, *parameters = option
    if kind == "extra":
        model = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=parameters[0],
                                     random_state=775, max_features=1.)
    elif kind == "random":
        model = RandomForestClassifier(n_estimators=64, min_samples_leaf=parameters[0],
                                       random_state=775, max_features=1.)
    elif kind == "tree":
        model = DecisionTreeClassifier(max_depth=11, min_samples_leaf=parameters[0],
                                       random_state=775)
    else:
        normalizer = StandardScaler().fit(data[train])
        data = normalizer.transform(data)
        model = SVC(C=parameters[0], gamma=parameters[1])
    return model.fit(data[train], truth[train]).predict(data[test])

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    lookup = {r["row_id"]: i for i, r in enumerate(rows)}
    x = coordinates(rows)
    truth = np.array([r["spin"] for r in rows])
    group = np.array([r["category"] for r in rows])
    matrix = {mode: features(x, group, mode) for mode in ("raw", "shell")}
    odd, even = x.T
    shell = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184])
    gaps = abs(x[:, :, None] - shell).min(axis=2)
    matrix["valence"] = np.column_stack((odd, even, odd+even, even-odd, gaps,
                                        gaps.prod(axis=1), (even-odd)/(odd+even)))
    split = read("spin_repeat_10_splits")
    settings = list(options())
    results, predictions = [], []
    for repeat in range(1,11):
        for target in GROUPS:
            assigned = [(lookup[r["row_id"]], r["partition"]) for r in split
                        if int(r["repeat"]) == repeat and r["tentative"] == "0"
                        and r["category"] == target]
            train = np.array([i for i, part in assigned if part == "train"])
            test = np.array([i for i, part in assigned if part == "holdout"])
            assert not np.intersect1d(train, test).size
            order = np.random.default_rng(68100+repeat).permutation(train)
            hits = np.zeros(len(settings), dtype=int)
            for valid in np.array_split(order, 4):
                fit = train[~np.isin(train, valid)]
                for i, (mode, params) in enumerate(settings):
                    guess = fit_predict(matrix[mode], truth, fit, valid, params)
                    hits[i] += (guess == truth[valid]).sum()
            best = int(hits.argmax())
            mode, params = settings[best]
            guess = fit_predict(matrix[mode], truth, train, test, params)
            correct = int((guess == truth[test]).sum())
            result = dict(repeat=repeat, category=target, test_rows=len(test), correct=correct,
                          accuracy=correct/len(test), features=mode, estimator=str(params),
                          cv_accuracy=hits[best]/len(train))
            results.append(result)
            predictions.extend(dict(repeat=repeat, category=target, row_id=rows[i]["row_id"],
                                    actual_spin=truth[i], predicted_spin=p)
                               for i,p in zip(test, guess))
            print(result, flush=True)
    write_csv("spin_repeat_trees_scores.csv", results, list(results[0]))
    write_csv("spin_repeat_trees_predictions.csv", predictions, list(predictions[0]))

if __name__ == "__main__":
    main()
