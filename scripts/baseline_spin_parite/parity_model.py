"""Fit a Z,N-only parity classifier and evaluate on the frozen test split."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SHELLS = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184])


def design(points):
    distances = points[:, :, None] - SHELLS
    shell = (distances >= 0).sum(axis=2)
    offset = np.take_along_axis(distances, (shell - 1)[:, :, None], axis=2)[:, :, 0]
    width = SHELLS[np.minimum(shell, len(SHELLS) - 1)] - SHELLS[shell - 1]
    filling = offset / np.maximum(width, 1)
    return points % 2, shell, filling


def distance_matrix(query, train, metric):
    difference = query[:, None, :] - train[None, :, :]
    dq, sq, fq = design(query)
    dt, st, ft = design(train)
    odd_even = (dq[:, None, :] != dt[None, :, :]).sum(axis=2)
    same_shell = (sq[:, None, :] != st[None, :, :]).sum(axis=2)
    z, n = np.moveaxis(difference, 2, 0)
    if metric == "manhattan":
        distance = (abs(z) + abs(n)).astype(float)
    elif metric == "isotope":
        distance = np.sqrt((2 * z) ** 2 + n**2)
    elif metric == "isotone":
        distance = np.sqrt(z**2 + (2 * n) ** 2)
    elif metric == "shell":
        distance = np.sqrt(z**2 + n**2) + 4 * same_shell
        distance += 3 * abs(fq[:, None, :] - ft[None, :, :]).sum(axis=2)
    else:
        distance = np.sqrt(z**2 + n**2)
    return distance, odd_even


def family(query, train, target):
    yield "majority", np.full(len(query), target.mean())
    _, mismatches = distance_matrix(query, train, "euclidean")
    same_group = mismatches == 0
    yield "odd-even majority", (same_group @ target + target.mean()) / (same_group.sum(axis=1) + 1)
    for metric in ("euclidean", "manhattan", "isotope", "isotone", "shell"):
        distance, mismatches = distance_matrix(query, train, metric)
        for penalty in (0, 2, 5, 10, 20, 100):
            weighted_distance = distance + penalty * mismatches
            nearest = np.argsort(weighted_distance, axis=1, kind="stable")[:, :31]
            local_distance = np.take_along_axis(weighted_distance, nearest, axis=1)
            local_target = target[nearest]
            for k in (1, 3, 5, 9, 15, 23, 31):
                for exponent in (0, 1, 2):
                    weights = (1 + local_distance[:, :k]) ** -exponent
                    yield (
                        f"{metric} penalty={penalty} k={k} power={exponent}",
                        (weights * local_target[:, :k]).sum(axis=1) / weights.sum(axis=1),
                    )
            for bandwidth in (1.5, 3, 5, 8, 12):
                weights = np.exp(-(weighted_distance - weighted_distance.min(axis=1)[:, None]) / bandwidth)
                yield f"{metric} penalty={penalty} bandwidth={bandwidth}", (weights @ target) / weights.sum(axis=1)


def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["parity"] in {"+", "-"}]
    points = np.array([(int(row["z"]), int(row["n"])) for row in rows])
    target = np.array([row["parity"] == "+" for row in rows], dtype=float)
    train = np.array([row["split"] == "train" for row in rows])
    assert set(map(tuple, points[train])).isdisjoint(map(tuple, points[~train]))
    groups, keys = np.unique(points[train], axis=0, return_inverse=True)
    x, y = points[train], target[train]
    scores = {}
    for seed in (130, 461, 902):
        folds = np.random.default_rng(seed).permutation(len(groups)) % 5
        for fold in range(5):
            valid = folds[keys] == fold
            for name, prediction in family(x[valid], x[~valid], y[~valid]):
                matches = np.count_nonzero((prediction >= .5) == y[valid])
                scores[name] = scores.get(name, 0) + int(matches)
    best = max(scores, key=scores.get)
    chosen = None
    for name, prediction in family(points[~train], x, y):
        if name == best:
            chosen = prediction
            break
    predicted = chosen >= .5
    majority = y.mean() >= .5
    test_rows = [row for row in rows if row["split"] == "test"]
    with (ROOT / "parity_list.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / "parity_predictions.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]) + ["predicted_parity", "positive_vote"])
        writer.writeheader()
        for row, sign, probability in zip(test_rows, predicted, chosen):
            writer.writerow(dict(row, predicted_parity="+" if sign else "-", positive_vote=float(probability)))
    actual = target[~train]
    correct = predicted == actual
    result = {
        "model": best,
        "configurations": len(scores),
        "training_cv_accuracy": scores[best] / (3 * len(y)),
        "train_rows": len(y),
        "test_rows": len(actual),
        "test_fraction": len(actual) / len(rows),
        "test_correct": int(correct.sum()),
        "test_accuracy": float(correct.mean()),
        "balanced_test_accuracy": float(np.mean([correct[actual == sign].mean() for sign in (0, 1)])),
        "test_majority_accuracy": float((actual == majority).mean()),
        "test_confusion": {
            f"actual_{sign}_predicted_{guess}": int(((actual == sign) & (predicted == guess)).sum())
            for sign in (0, 1) for guess in (0, 1)
        },
    }
    (ROOT / "parity_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
