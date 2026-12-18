"""Compare anisotropic kernel ridge and chain-local voting for odd-A spin."""
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from spin_model import estimates, write_csv

ROOT = Path(__file__).resolve().parent
GAPS = np.array([2, 8, 14, 20, 28, 40, 50, 64, 82, 92, 126])

def kernel(a, b, scale, ratio, barrier, power):
    distance = np.abs(a[:, None] - b) * [ratio, 1]
    bands = np.searchsorted(GAPS, a[:, 0], side="right")
    other = np.searchsorted(GAPS, b[:, 0], side="right")
    distance[:, :, 0] += barrier * np.abs(bands[:, None] - other)
    return np.exp(-(distance.sum(axis=2) / scale) ** power)

def score_family(x, y, query, configs):
    cached = {}
    for scale, ratio, barrier, power, ridge in configs:
        key = scale, ratio, barrier, power
        if key not in cached:
            cached = {key: (kernel(x, x, *key), kernel(query, x, *key))}
        matrix, weights = cached[key]
        if ridge is None:
            yield weights @ y
        else:
            yield weights @ np.linalg.solve(matrix + ridge * np.eye(len(x)), y)

def model_scores(x, query, model):
    if model["family"] == "incumbent":
        previous = model["incumbent"]
        scores = estimates(np.array(previous["training_xy"]),
                           np.array(previous["training_y"]), query,
                           len(previous["classes"]), previous["settings"])
        return sum(scores).argmax(axis=1)
    x, query = x[:, model["axes"]], query[:, model["axes"]]
    one_hot = np.eye(len(model["classes"]))[model["training_y"]]
    return next(score_family(x, one_hot, query, [model["setting"]])).argmax(axis=1)

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["spin"] and r["category"] in ("EO", "OE")]
    configs = list(product((2., 5., 10., 20.), (1., 3., 6., 12.), (0., 5., 15.),
                           (1., 2.), (None, .01, .1, 1.)))
    previous = json.loads((ROOT / "spin_models.json").read_text(encoding="utf-8"))
    metrics, predictions, models = {}, [], {}
    for group in ("EO", "OE"):
        train = [r for r in rows if r["category"] == group and r["split"] == "train"]
        test = [r for r in rows if r["category"] == group and r["split"] == "test"]
        x, query = [np.array([(int(r["z"]), int(r["n"])) for r in part])
                    for part in (train, test)]
        axes = [1, 0] if group == "EO" else [0, 1]
        classes, y = np.unique([r["spin"] for r in train], return_inverse=True)
        encoded = np.eye(len(classes))[y]
        cv = np.zeros(len(configs))
        for seed in (700, 701, 702, 703):
            for fold in np.array_split(np.random.default_rng(seed).permutation(len(x)), 5):
                keep = ~np.isin(np.arange(len(x)), fold)
                guesses = score_family(x[keep][:, axes], encoded[keep], x[fold][:, axes], configs)
                cv += [(p.argmax(axis=1) == y[fold]).sum() for p in guesses]
        best = int(cv.argmax())
        candidate_cv = cv[best] / (4 * len(x))
        incumbent_cv = previous[group]["cv_accuracy"]
        model = dict(family="ridge_or_vote", axes=axes, setting=configs[best],
                     training_xy=x.tolist(), training_y=y.tolist(), classes=classes.tolist())
        if incumbent_cv >= candidate_cv:
            model.update(family="incumbent", incumbent=previous[group])
        models[group] = model
        labels = classes[model_scores(x, query, model)]
        correct = sum(label == row["spin"] for row, label in zip(test, labels))
        predictions.extend(dict(row, predicted_spin=label, correct=int(label == row["spin"]))
                           for row, label in zip(test, labels))
        metrics[group] = dict(family=model["family"], candidate_cv=float(candidate_cv),
                              incumbent_cv=incumbent_cv, candidate_count=len(configs),
                              setting=configs[best], train_rows=len(train), test_rows=len(test),
                              correct=int(correct), accuracy=correct / len(test))
    write_csv("spin_odd_a_search_predictions.csv", predictions, list(predictions[0]))
    for name, value in (("models", models), ("metrics", metrics)):
        (ROOT / f"spin_odd_a_search_{name}.json").write_text(json.dumps(value, indent=2) + "\n",
                                                          encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

