"""Training-only alternative classifier search on the secondary spin split."""
import csv
import itertools
import json

import numpy as np

from spin_sklearn_search import ExtraTreesClassifier, RepeatedKFold, ROOT, SVC, clone, tree_features
from joblib import dump
from spin_model import predict, write_csv


def candidates():
    for leaf, features in itertools.product((1, 2, 4), ("sqrt", 1.0)):
        yield ExtraTreesClassifier(n_estimators=60, min_samples_leaf=leaf,
                                   max_features=features, random_state=700)
    for c, gamma in itertools.product((1, 10, 50), (.001, .01, .05)):
        yield SVC(C=c, gamma=gamma)


def main():
    with (ROOT / "spin_75_25_split.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    incumbent = json.loads((ROOT / "spin_75_25_models.json").read_text(encoding="utf-8"))
    output = {}
    evaluated = []
    for group in ("EO", "OE"):
        subset = [r for r in rows if r["category"] == group and r["experiment_split"] == "train"]
        x = np.array([(int(r["z"]), int(r["n"])) for r in subset])
        y = np.array([r["spin"] for r in subset])
        folds = list(RepeatedKFold(n_splits=5, n_repeats=2, random_state=700).split(x))
        results = []
        incumbent_hits = 0
        for a, b in folds:
            labels, enc = np.unique(y[a], return_inverse=True)
            model = dict(incumbent[group], classes=labels, training_xy=x[a], training_y=enc)
            incumbent_hits += int((predict(model, x[b]) == y[b]).sum())
        for mode, data in (("raw", x), ("shell", tree_features(x))):
            for model in candidates():
                hits = sum(int((clone(model).fit(data[a], y[a]).predict(data[b]) == y[b]).sum())
                           for a, b in folds)
                results.append((hits / (2 * len(y)), mode, model))
        results.sort(key=lambda row: -row[0])
        accuracy, mode, estimator = results[0]
        valid = [r for r in rows if r["category"] == group and r["experiment_split"] == "validation"]
        coordinates = np.array([(int(r["z"]), int(r["n"])) for r in valid])
        training_features = x if mode == "raw" else tree_features(x)
        validation_features = coordinates if mode == "raw" else tree_features(coordinates)
        predictions = estimator.fit(training_features, y).predict(validation_features)
        dump(dict(estimator=estimator, features=mode),
             ROOT / f"spin_75_25_extratrees_{group}.joblib")
        evaluated.extend(dict(row, predicted_spin=prediction,
                              correct=int(prediction == row["spin"]))
                         for row, prediction in zip(valid, predictions))
        hit = int(sum(p == r["spin"] for p, r in zip(predictions, valid)))
        output[group] = dict(
            incumbent_accuracy=incumbent_hits / (2 * len(y)),
            validation_correct=hit,
            validation_rows=len(valid),
            validation_accuracy=hit / len(valid),
            alternatives=[dict(estimator=str(model), features=features, accuracy=score)
                          for score, features, model in results],
        )
        print(group, output[group]["incumbent_accuracy"], accuracy, hit, len(valid), flush=True)
    write_csv("spin_75_25_extratrees_predictions.csv", evaluated, list(evaluated[0]))
    (ROOT / "spin_75_25_sklearn_cv.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


