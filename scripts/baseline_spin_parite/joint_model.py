"""Predict joint NuDat spin and parity from Z and N using local class frequencies."""
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

SHELLS = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184])
METRICS = (
    "manhattan", "chebyshev", "euclidean", "chain", "shell", "majority", "even_odd",
    "proton_shell", "neutron_shell",
)
CONFIGURATIONS = (
    list(product(METRICS[:5], (1, 2, 4, 7, 12, 20), (0, 0.15, 0.5)))
    + [("majority", 1, 1), ("even_odd", 1, 0)]
    + list(product(METRICS[7:], (1, 2, 4, 7, 12), (0, 0.15)))
)


def shell_distance(values):
    return abs(values[:, :, None] - SHELLS).min(axis=2)


def probabilities(train, target, labels, label_count, configs=CONFIGURATIONS):
    indicators = np.eye(label_count)[labels]
    pair = (train % 2 == target[:, None, :] % 2).all(axis=2)
    delta = abs(target[:, None, :] - train)
    manhattan = delta.sum(axis=2)
    same_chain = (delta == 0).any(axis=2)
    offset = abs(shell_distance(target)[:, None, :] - shell_distance(train))
    distances = {
        "manhattan": manhattan,
        "chebyshev": delta.max(axis=2),
        "euclidean": np.linalg.norm(delta, axis=2),
        "chain": manhattan * np.where(same_chain, 0.5, 1),
        "shell": manhattan * 0.75 + offset.sum(axis=2),
        "majority": np.zeros_like(manhattan),
        "even_odd": np.zeros_like(manhattan),
        "proton_shell": delta[:, :, 0] + delta[:, :, 1] * 0.25 + offset[:, :, 0],
        "neutron_shell": delta[:, :, 1] + delta[:, :, 0] * 0.25 + offset[:, :, 1],
    }
    for metric, scale, pair_weight in configs:
        weights = np.exp(-distances[metric] / scale) * np.where(pair, 1, pair_weight)
        scores = weights @ indicators
        # Use the training prior for a target with no matching neighbours.
        scores += 1e-10 * indicators.mean(axis=0)
        yield scores / scores.sum(axis=1, keepdims=True)


def choose_model(x, y, groups, classes):
    hits = np.zeros(len(CONFIGURATIONS), dtype=int)
    for seed in (103, 247, 389):
        rng = np.random.default_rng(seed)
        unique_groups = rng.permutation(np.unique(groups))
        for fold in np.array_split(unique_groups, 5):
            validation = np.isin(groups, fold)
            train = ~validation
            hits += [
                (p.argmax(axis=1) == y[validation]).sum()
                for p in probabilities(x[train], x[validation], y[train], classes)
            ]
    index = int(hits.argmax())
    return CONFIGURATIONS[index], float(hits[index] / (3 * len(y)))


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "labels.csv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = [row for row in reader if row["spin"] and row["parity"]]
    features = np.array([(int(row["z"]), int(row["n"])) for row in rows])
    groups = np.unique(features, axis=0, return_inverse=True)[1]
    truth = np.array([row["spin"] + row["parity"] for row in rows])
    train = np.array([row["split"] == "train" for row in rows])
    test = np.array([row["split"] == "test" for row in rows])
    assert (train ^ test).all()
    assert not set(groups[train]) & set(groups[test])

    labels, encoded = np.unique(truth[train], return_inverse=True)
    config, cv = choose_model(features[train], encoded, groups[train], len(labels))
    scores = next(probabilities(features[train], features[test], encoded, len(labels), [config]))
    prediction = labels[scores.argmax(axis=1)]
    test_truth = truth[test]
    mode = labels[np.bincount(encoded).argmax()]
    by_nuclide = defaultdict(Counter)
    for group, actual in zip(groups[test], test_truth):
        by_nuclide[group][actual] += 1

    result = {
        "model": dict(zip(("distance", "scale", "different_even_odd_weight"), config)),
        "candidate_count": len(CONFIGURATIONS),
        "training_cv_accuracy": cv,
        "rows": len(rows),
        "training_rows": int(train.sum()),
        "test_rows": int(test.sum()),
        "training_nuclides": len(set(groups[train])),
        "test_nuclides": len(set(groups[test])),
        "exact_correct": int(np.sum(prediction == test_truth)),
        "exact_accuracy": float(np.mean(prediction == test_truth)),
        "spin_accuracy": float(np.mean([p[:-1] for p in prediction] == np.array([t[:-1] for t in test_truth]))),
        "parity_accuracy": float(np.mean([p[-1] for p in prediction] == np.array([t[-1] for t in test_truth]))),
        "majority_baseline_label": mode,
        "majority_baseline_accuracy": float(np.mean(test_truth == mode)),
        "test_nuclides_with_multiple_joint_labels": sum(len(counts) > 1 for counts in by_nuclide.values()),
        "maximum_possible_test_accuracy_for_one_label_per_nuclide": (
            sum(max(counts.values()) for counts in by_nuclide.values()) / len(test_truth)
        ),
    }
    print(json.dumps(result, indent=2))
    (directory / "joint_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (directory / "joint_list.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)
    with (directory / "joint_predictions.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fields + ["prediction", "correct"])
        writer.writeheader()
        for row, predicted, actual in zip((row for row, use in zip(rows, test) if use), prediction, test_truth):
            writer.writerow(dict(row, prediction=predicted, correct=int(predicted == actual)))


if __name__ == "__main__":
    main()
