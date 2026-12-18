"""Learn piecewise constant spin regions within the odd nucleon coordinate."""
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from spin_model import write_csv

ROOT = Path(__file__).resolve().parent
SHELLS = np.array([2, 8, 20, 28, 50, 82, 126])
SEEDS = (700, 701, 702, 703)

def region_votes(x, y, query, count, axes, cost, context, shell_factor):
    odd, even = axes
    points = np.arange(1, max(x[:, odd].max(), query[:, odd].max()) + 1, 2)
    indices = x[:, odd] // 2
    observed = np.eye(count)[y]
    even_distances = np.abs(query[:, even, None] - x[:, even])
    weights = np.exp(-even_distances / context)
    # Normalize to a comparable sample weight for each query.
    weights *= np.maximum(weights.max(axis=1, keepdims=True), 1e-30) ** -1
    votes = np.zeros((len(query), len(points), count))
    for i, index in enumerate(indices):
        votes[:, index] += weights[:, i, None] * observed[i]
    score = votes[:, 0]
    n_query = np.arange(len(query))
    shell_group = np.searchsorted(SHELLS, points, side="right")
    track = np.empty((len(points), len(query), count), dtype=int)
    classes = np.arange(count)
    for i in range(1, len(points)):
        penalty = cost * (shell_factor if shell_group[i] != shell_group[i - 1] else 1)
        best = score.argmax(axis=1)
        switch = score[n_query, best, None] - penalty
        track[i] = np.where(score >= switch, classes, best[:, None])
        score = np.maximum(score, switch) + votes[:, i]
    labels = score.argmax(axis=1)
    selected = np.empty(len(query), dtype=int)
    for i in range(len(points) - 1, -1, -1):
        mask = query[:, odd] // 2 == i
        selected[mask] = labels[mask]
        if i:
            labels = track[i, n_query, labels]
    return selected

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["spin"]]
    configs = list(product((.15, .4, .8, 1.2, 2.), (3., 8., 18., 100.), (.15, .5, 1.)))
    metrics, out, models = {}, [], {}
    for group, axes in (("EO", (1, 0)), ("OE", (0, 1))):
        train, test = ([r for r in rows if r["split"] == split and r["category"] == group]
                       for split in ("train", "test"))
        x, query = (np.array([(int(r["z"]), int(r["n"])) for r in part])
                    for part in (train, test))
        classes, y = np.unique([r["spin"] for r in train], return_inverse=True)
        cv = np.zeros(len(configs))
        for seed in SEEDS:
            for fold in np.array_split(np.random.default_rng(seed).permutation(len(train)), 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                for i, config in enumerate(configs):
                    guess = region_votes(x[keep], y[keep], x[fold], len(classes), axes, *config)
                    cv[i] += (guess == y[fold]).sum()
        i = int(cv.argmax())
        model = dict(x=x.tolist(), y=y.tolist(), classes=classes.tolist(),
                     axes=axes, config=configs[i])
        models[group] = model
        predicted = classes[region_votes(x, y, query, len(classes), axes, *configs[i])]
        correct = sum(p == row["spin"] for p, row in zip(predicted, test))
        metrics[group] = dict(cv_accuracy=cv[i] / (len(SEEDS) * len(train)),
                              configuration=configs[i], correct=int(correct), test_rows=len(test),
                              accuracy=correct / len(test))
        out.extend(dict(row, predicted_spin=p, correct=int(p == row["spin"]))
                   for row, p in zip(test, predicted))
    write_csv("spin_region_predictions.csv", out, list(out[0]))
    for name, value in (("metrics", metrics), ("models", models)):
        (ROOT / f"spin_region_{name}.json").write_text(json.dumps(value, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

