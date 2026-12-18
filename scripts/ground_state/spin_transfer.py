"""Test cross-group transfer between nuclei with one unpaired nucleon."""
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from spin_model import predict, write_csv

ROOT = Path(__file__).resolve().parent
GAPS = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184, 250])
SEEDS = (700, 701, 702, 703)
CONFIGS = list(product((2, 4, 8, 16), (1, 3, 8), (0, 4, 12),
                       (0, .1, .35, 1), (0, 1, 2)))

def coordinates(rows):
    x = np.array([(int(r["z"]), int(r["n"])) for r in rows])
    return np.where((x[:, :1] % 2) == 1, x, x[:, ::-1])

def votes(train, groups, y, query, qgroup):
    odd_gap = np.abs(query[:, None, 0] - train[:, 0])
    even_gap = np.abs(query[:, None, 1] - train[:, 1])
    train_shell = np.searchsorted(GAPS, train[:, 0], side="right") - 1
    query_shell = np.searchsorted(GAPS, query[:, 0], side="right") - 1
    crossing = np.abs(query_shell[:, None] - train_shell)
    lower = np.abs((query[:, 0] - GAPS[query_shell])[:, None] -
                   (train[:, 0] - GAPS[train_shell]))
    upper = np.abs((GAPS[query_shell + 1] - query[:, 0])[:, None] -
                   (GAPS[train_shell + 1] - train[:, 0]))
    unlike = qgroup[:, None] != groups
    for width, anisotropy, barrier, transfer, alignment in CONFIGS:
        difference = odd_gap
        if alignment:
            relative = lower if alignment == 1 else np.minimum(lower, upper)
            difference = np.where(unlike, relative + .25 * odd_gap, odd_gap)
        distance = difference * anisotropy + even_gap + crossing * barrier
        with np.errstate(divide="ignore"):
            log_weight = -distance / width + np.log(np.where(unlike, transfer, 1.))
        weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
        yield (weight @ y).argmax(axis=1)

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["spin"] and r["category"] in ("EO", "OE")]
    train, test = ([r for r in rows if r["split"] == s] for s in ("train", "test"))
    x = coordinates(train)
    query = coordinates(test)
    groups = np.array([r["category"] for r in train])
    qgroup = np.array([r["category"] for r in test])
    classes, y = np.unique([r["spin"] for r in train], return_inverse=True)
    encoded = np.eye(len(classes))[y]
    hits = {g: np.zeros(len(CONFIGS), dtype=int) for g in ("EO", "OE")}
    for g in hits:
        group_indices = np.flatnonzero(groups == g)
        for seed in SEEDS:
            ordered = np.random.default_rng(seed).permutation(group_indices)
            for fold in np.array_split(ordered, 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                predicted = np.array(list(votes(x[keep], groups[keep], encoded[keep],
                                                x[fold], groups[fold])))
                hits[g] += (predicted == y[fold]).sum(axis=1)
    selected = {g: int(hits[g].argmax()) for g in hits}
    metrics, predictions = {}, []
    test_votes = list(votes(x, groups, encoded, query, qgroup))
    incumbent = json.loads((ROOT / "spin_models.json").read_text(encoding="utf-8"))
    for g, index in selected.items():
        mask = qgroup == g
        transfer_cv = hits[g][index] / (len(SEEDS) * (groups == g).sum())
        incumbent_cv = incumbent[g]["cv_accuracy"]
        use_transfer = transfer_cv > incumbent_cv
        labels = (classes[test_votes[index][mask]] if use_transfer else
                  predict(incumbent[g], query[mask, ::-1] if g == "EO" else query[mask]))
        matches = [dict(row, predicted_spin=label, correct=int(label == row["spin"]))
                   for row, label in zip((r for r in test if r["category"] == g), labels)]
        predictions.extend(matches)
        correct = sum(r["correct"] for r in matches)
        metrics[g] = dict(transfer_cv_accuracy=transfer_cv, incumbent_cv_accuracy=incumbent_cv,
                          selected_model="transfer" if use_transfer else "incumbent",
                          configuration=CONFIGS[index], configurations=len(CONFIGS),
                          correct=correct, test_rows=len(matches), accuracy=correct / len(matches))
    write_csv("spin_transfer_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_transfer_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()



