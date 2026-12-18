"""Evaluate a spherical shell filling prior for odd-A ground-state spin."""
import csv
import json
from itertools import product

import numpy as np

from spin_model import ROOT, write_csv
from spin_transfer import coordinates, SEEDS

# Schematic spherical shell ordering, with each subshell holding 2j+1.
TWICE_J = np.array([1, 3, 1, 5, 1, 3, 7, 3, 5, 1, 9,
                    7, 5, 3, 1, 11, 9, 7, 5, 3, 1, 13,
                    9, 7, 5, 3, 1, 15])
EDGES = np.r_[0, np.cumsum(TWICE_J + 1)]
CONFIGS = list(product((3, 8, 16), (1, 4, 10), (0., .35, 1.),
                       (.0, .1, .25, .5, 1.), (.5, 2., 5.)))

def estimates(x, groups, y, query, target, classes):
    delta = np.abs(query[:, None] - x)
    same = groups == target
    low, high = EDGES[:-1], EDGES[1:]
    odd = query[:, :1]
    outside = np.maximum(np.maximum(low + 1 - odd, odd - high), 0)
    orbital_labels = np.array([f"{j}/2" for j in TWICE_J])
    one_hot = orbital_labels[:, None] == classes
    # Spread mass across nearby subshells when filling order is uncertain.
    priors = {}
    for orbit_width in (.5, 2., 5.):
        prior = np.exp(-outside / orbit_width) @ one_hot
        priors[orbit_width] = prior / prior.sum(axis=1, keepdims=True)
    empirical = {}
    for width, ratio, transfer, strength, orbit_width in CONFIGS:
        key = width, ratio, transfer
        if key not in empirical:
            distance = (delta @ np.array([ratio, 1])) / width
            with np.errstate(divide="ignore"):
                distance -= np.log(np.where(same, 1., transfer))
            weight = np.exp(-distance + distance.min(axis=1, keepdims=True))
            empirical[key] = (weight @ y) / weight.sum(axis=1, keepdims=True)
        prior = priors[orbit_width]
        yield ((1. - strength) * empirical[key] + strength * prior).argmax(axis=1)

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["spin"] and row["category"] in ("EO", "OE")]
    train, test = ([r for r in rows if r["split"] == split] for split in ("train", "test"))
    x = coordinates(train)
    query = coordinates(test)
    groups = np.array([r["category"] for r in train])
    test_groups = np.array([r["category"] for r in test])
    labels = sorted(set([r["spin"] for r in train] + [f"{j}/2" for j in TWICE_J]))
    classes = np.array(labels)
    y = np.searchsorted(classes, [r["spin"] for r in train])
    one_hot = np.eye(len(classes))[y]
    metrics, predictions = {}, []
    for group, reference in (("EO", .716), ("OE", .793)):
        indices = np.flatnonzero(groups == group)
        hits = np.zeros(len(CONFIGS), dtype=int)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(indices)
            for fold in np.array_split(order, 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                guesses = estimates(x[keep], groups[keep], one_hot[keep], x[fold], group, classes)
                hits += [(guess == y[fold]).sum() for guess in guesses]
        best = int(hits.argmax())
        subset = [r for r in test if r["category"] == group]
        guesses = estimates(x, groups, one_hot, query[test_groups == group], group, classes)
        predicted = classes[next(guess for i, guess in enumerate(guesses) if i == best)]
        evaluated = [dict(row, predicted_spin=label, correct=int(label == row["spin"]))
                     for row, label in zip(subset, predicted)]
        predictions.extend(evaluated)
        correct = sum(row["correct"] for row in evaluated)
        metrics[group] = dict(configurations=len(CONFIGS), selected=CONFIGS[best],
                              cv_accuracy=hits[best] / (len(indices) * len(SEEDS)),
                              correct=correct, test_rows=len(subset), accuracy=correct / len(subset),
                              reference=reference, exceeds_reference=correct / len(subset) > reference)
    write_csv("spin_shell_prior_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_shell_prior_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

