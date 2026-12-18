"""Use tentative spin assignments in the training partition as soft labels."""
import csv
import json
import re
from itertools import product

import numpy as np

from spin_model import ROOT, write_csv
from spin_transfer import SEEDS, coordinates

GAPS = np.array([2, 8, 20, 28, 50, 82, 126])
CONFIGS = list(product((2, 4, 8, 16), (1, 3, 8), (0, 4, 12),
                       (0., .35, 1.), (0., .15, .4, .75, 1.)))

def candidates(row):
    if row["spin"]:
        return [row["spin"]]
    return sorted(set(re.findall(r"(?<![\d/])\d+/2(?!\d)", row["spinParity"])))

def score(x, group, weak, soft, query, target):
    delta = np.abs(query[:, None, :] - x)
    shell_delta = np.abs(np.searchsorted(GAPS, query[:, :1], side="right") -
                         np.searchsorted(GAPS, x[:, 0], side="right"))
    for width, ratio, barrier, transfer, weak_weight in CONFIGS:
        eligible = np.where(group == target, 1., transfer)
        eligible *= np.where(weak, weak_weight, 1.)
        distance = (ratio * delta[:, :, 0] + delta[:, :, 1] + barrier * shell_delta) / width
        with np.errstate(divide="ignore"):
            log_weight = -distance + np.log(eligible)
        weights = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
        yield (weights @ soft).argmax(axis=1)

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] in ("EO", "OE")]
    train = [r for r in rows if r["split"] == "train" and candidates(r)]
    test = [r for r in rows if r["split"] == "test" and r["spin"]]
    x, q = coordinates(train), coordinates(test)
    group = np.array([r["category"] for r in train])
    weak = np.array([not r["spin"] for r in train])
    classes = np.array(sorted({label for row in train for label in candidates(row)}))
    soft = np.array([np.isin(classes, candidates(row)) for row in train], dtype=float)
    soft /= soft.sum(axis=1, keepdims=True)
    truth = soft.argmax(axis=1)
    previous = json.loads((ROOT / "spin_transfer_metrics.json").read_text(encoding="utf-8"))
    incumbent = json.loads((ROOT / "spin_models.json").read_text(encoding="utf-8"))
    metrics, predictions = {}, []
    for g, threshold in (("EO", .716), ("OE", .793)):
        indices = np.flatnonzero((group == g) & ~weak)
        hits = np.zeros(len(CONFIGS), dtype=int)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(indices)
            for fold in np.array_split(order, 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                guesses = score(x[keep], group[keep], weak[keep], soft[keep], x[fold], g)
                hits += [(guess == truth[fold]).sum() for guess in guesses]
        best = int(hits.argmax())
        mask = np.array([r["category"] == g for r in test])
        guesses = score(x, group, weak, soft, q[mask], g)
        predicted = classes[next(guess for i, guess in enumerate(guesses) if i == best)]
        subset = [r for r in test if r["category"] == g]
        evaluated = [dict(row, predicted_spin=label, correct=int(label == row["spin"]))
                     for row, label in zip(subset, predicted)]
        predictions.extend(evaluated)
        correct = sum(row["correct"] for row in evaluated)
        cv = hits[best] / (len(SEEDS) * len(indices))
        metrics[g] = dict(confirmed_train=len(indices),
                          tentative_train=int(((group == g) & weak).sum()),
                          configurations=len(CONFIGS), selected=CONFIGS[best],
                          cv_accuracy=cv, previous_cv_accuracy=max(
                              previous[g]["transfer_cv_accuracy"], incumbent[g]["cv_accuracy"]),
                          correct=correct, test_rows=len(subset), accuracy=correct / len(subset),
                          reference=threshold, exceeds_reference=correct / len(subset) > threshold)
    write_csv("spin_weak_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_weak_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

