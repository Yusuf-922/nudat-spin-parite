"""Training-only comparison of additional ground-state spin classifiers."""
import csv
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "deps"))

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RepeatedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from spin_model import predict, tree_features


def candidates():
    for kind in (RandomForestClassifier, ExtraTreesClassifier):
        for leaf, features in itertools.product((1, 3, 6), ("sqrt", 1.0)):
            yield kind(n_estimators=40, min_samples_leaf=leaf, max_features=features, random_state=700)
    for c, gamma in itertools.product((0.5, 3, 20, 100), (0.05, 0.2, 1, 5)):
        yield make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma))
    for leaf, nodes in itertools.product((3, 7, 12), (5, 15)):
        yield HistGradientBoostingClassifier(min_samples_leaf=leaf, max_leaf_nodes=nodes,
                                             max_iter=75, random_state=700)
    for width, alpha in itertools.product((16, 48), (.001, .1, 1)):
        yield make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(width,), alpha=alpha,
                             solver="lbfgs", max_iter=1000, random_state=700))


def features(x, mode, category):
    if mode == "raw":
        return x
    odd = 1 if category == "EO" else 0
    if mode == "anisotropic":
        return x * ((1, 8) if odd else (8, 1))
    return tree_features(x)


def fit(group, x, y):
    folds = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=700).split(x))
    outcomes = []
    for mode in ("raw", "shell"):
        data = features(x, mode, group)
        for candidate in candidates():
            hits = sum((clone(candidate).fit(data[a], y[a]).predict(data[b]) == y[b]).sum()
                       for a, b in folds)
            outcomes.append((hits / (3 * len(y)), mode, candidate))
    return sorted(outcomes, key=lambda row: -row[0])


def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    metrics = {}
    for group in ("EO", "OE", "OO"):
        train = [row for row in rows if row["category"] == group and row["spin"] and row["split"] == "train"]
        x = np.array([(int(r["z"]), int(r["n"])) for r in train])
        y = np.array([r["spin"] for r in train])
        result = fit(group, x, y)
        metrics[group] = [{"cv_accuracy": acc, "features": mode, "estimator": str(model)}
                          for acc, mode, model in result]
        print(group, metrics[group][:3], flush=True)
    (ROOT / "spin_sklearn_cv.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

