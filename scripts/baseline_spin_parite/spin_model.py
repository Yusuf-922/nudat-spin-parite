"""Spin classification from proton and neutron counts with grouped training validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SHELLS = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184])


def kernel_settings():
    for width in (0.7, 1.5, 2.5, 4, 7, 12, 24):
        for parallel in (1, 2, 4, 8, 16, 32):
            for shell in (0, 1):
                yield width, parallel, shell


def distances(train, query):
    delta = np.abs(query[:, None, :] - train)
    group = query % 2
    same_group = (group[:, None, :] == train % 2).all(axis=2)
    crosses_shell = (
        np.searchsorted(SHELLS, query)[:, None, :] != np.searchsorted(SHELLS, train)
    )
    single_odd = group.sum(axis=1) == 1
    return delta, same_group, crosses_shell, group * single_odd[:, None]


def scores(train, y, query, class_count, settings):
    delta, same_group, crosses_shell, odd_coordinate = distances(train, query)
    values = np.eye(class_count)[y]
    prior = values.mean(axis=0)
    for width, parallel, shell in settings:
        weight = 1 + (parallel - 1) * odd_coordinate
        distance = (delta * weight[:, None, :]).sum(axis=2)
        barrier = (crosses_shell * weight[:, None, :]).sum(axis=2)
        log_weight = np.where(same_group, -(distance + 2 * shell * barrier) / width, -np.inf)
        best = np.max(log_weight, axis=1, keepdims=True)
        best[~np.isfinite(best)] = 0
        votes = np.exp(log_weight - best) @ values
        votes += 1e-12 * prior
        yield votes / votes.sum(axis=1, keepdims=True)


def select(x, y, class_count):
    settings = list(kernel_settings())
    groups, inverse = np.unique(x, axis=0, return_inverse=True)
    hits = np.zeros((4, len(settings)))
    observations = np.zeros(4, dtype=int)
    for seed in (700, 701, 702, 703):
        for fold in np.array_split(np.random.default_rng(seed).permutation(len(groups)), 5):
            valid = np.isin(inverse, fold)
            strata = (x[valid] % 2) @ np.array([2, 1])
            observations += np.bincount(strata, minlength=4)
            for index, probability in enumerate(scores(x[~valid], y[~valid], x[valid], class_count, settings)):
                correct = probability.argmax(axis=1) == y[valid]
                hits[:, index] += np.bincount(strata[correct], minlength=4)
    # Average near-best kernels to stabilize predictions in each even/odd stratum.
    selection = [np.flatnonzero(group >= group.max() - max(2, .01 * count))
                 for group, count in zip(hits, observations)]
    return [settings[i] for i in sorted(set(np.concatenate(selection)))], [
        {settings[i] for i in group} for group in selection
    ], hits.max(axis=1) / observations


def predict(x, y, query, class_count, settings, selection):
    strata = (query % 2) @ np.array([2, 1])
    probabilities = np.zeros((len(query), class_count))
    for config, probability in zip(settings, scores(x, y, query, class_count, settings)):
        for index, chosen in enumerate(selection):
            if config in chosen:
                probabilities[strata == index] += probability[strata == index] / len(chosen)
    return probabilities.argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", nargs=2, type=int, metavar=("Z", "N"))
    args = parser.parse_args()
    with (ROOT / "labels.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["spin"]]
    x = np.array([(int(row["z"]), int(row["n"])) for row in rows])
    classes, y = np.unique([row["spin"] for row in rows], return_inverse=True)
    train = np.array([row["split"] == "train" for row in rows])
    assert not set(map(tuple, x[train])) & set(map(tuple, x[~train]))
    settings, selection, cv = select(x[train], y[train], len(classes))
    if args.predict:
        predicted = predict(x[train], y[train], np.array([args.predict]), len(classes), settings, selection)
        print(classes[predicted[0]])
        return
    estimated = predict(x[train], y[train], x[~train], len(classes), settings, selection)
    strata = (x % 2) @ np.array([2, 1])
    modes = [np.bincount(y[train & (strata == stratum)], minlength=len(classes)).argmax()
             for stratum in range(4)]
    correct = estimated == y[~train]
    metrics = {
        "rows": len(rows),
        "train_rows": int(train.sum()),
        "test_rows": int((~train).sum()),
        "test_nuclides": int(len(np.unique(x[~train], axis=0))),
        "test_fraction": float((~train).mean()),
        "correct": int(correct.sum()),
        "exact_spin_accuracy": float(correct.mean()),
        "constant_baseline": float((np.bincount(y[train]).argmax() == y[~train]).mean()),
        "even_odd_baseline": float((np.array(modes)[strata[~train]] == y[~train]).mean()),
        "best_inner_validation_by_stratum": cv.tolist(),
        "kernel_settings_by_stratum": [sorted(group) for group in selection],
    }
    for filename, output in (
        ("spin_list.csv", rows),
        ("spin_predictions.csv", [dict(row, predicted_spin=classes[label], correct=int(hit))
                                  for row, label, hit in zip((r for r in rows if r["split"] == "test"),
                                                             estimated, correct)]),
    ):
        with (ROOT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
    report = json.dumps(metrics, indent=2)
    (ROOT / "spin_metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
