"""Learn tentative spin probabilities by diffusion on training nuclei."""
import csv
import json
from itertools import product

import numpy as np

from spin_model import ROOT, write_csv
from spin_transfer import SEEDS, coordinates
from spin_weak import GAPS, candidates

KERNELS = list(product((2, 4, 8, 16), (1, 3, 8), (0, 4, 12), (.0, .35, 1.)))
UPDATES = ((0, 1.), (2, 1.), (5, 1.), (5, .5), (10, .5))

def weights(train, group, query, query_group, option):
    width, ratio, barrier, transfer = option
    delta = np.abs(query[:, None, :] - train)
    shells = np.searchsorted(GAPS, train[:, 0], side="right")
    query_shells = np.searchsorted(GAPS, query[:, 0], side="right")
    gap = np.abs(query_shells[:, None] - shells)
    distance = (ratio * delta[:, :, 0] + delta[:, :, 1] + barrier * gap) / width
    cross = query_group[:, None] != group
    with np.errstate(divide="ignore"):
        return -distance + np.log(np.where(cross, transfer, 1.))

def normalize(log_weight):
    shifted = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)

def guesses(train, groups, soft, weak, query, query_groups, options):
    allowed = soft > 0
    labeled = allowed.any(axis=1)
    known = labeled & ~weak
    tentative = labeled & weak
    for kernel, updates in options:
        graph = weights(train, groups, train, groups, kernel)
        np.fill_diagonal(graph, -np.inf)
        adjacency = normalize(graph)
        label_mass = soft.copy()
        query_weights = weights(train, groups, query, query_groups, kernel)
        steps = sorted({steps for steps, _ in updates})
        by_step = {0: label_mass}
        for step in range(1, steps[-1] + 1):
            pooled = adjacency @ label_mass
            constrained = pooled[tentative] * allowed[tentative] + .1 * soft[tentative]
            pooled[tentative] = constrained / constrained.sum(axis=1, keepdims=True)
            pooled[known] = soft[known]
            label_mass = pooled
            if step in steps:
                by_step[step] = label_mass
        for step, weak_weight in updates:
            votes = np.where(weak, weak_weight, 1.)
            if step == 0:
                votes *= labeled
            with np.errstate(divide="ignore"):
                distribution = normalize(query_weights + np.log(votes)) @ by_step[step]
            yield distribution.argmax(axis=1)

def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] in ("EO", "OE")]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test" and r["spin"]]
    x, q = coordinates(train), coordinates(test)
    groups = np.array([r["category"] for r in train])
    qgroups = np.array([r["category"] for r in test])
    weak = np.array([not r["spin"] for r in train])
    classes = np.array(sorted({label for row in train for label in candidates(row)}))
    soft = np.array([np.isin(classes, candidates(row)) for row in train], dtype=float)
    soft /= np.maximum(soft.sum(axis=1, keepdims=True), 1)
    truth = soft.argmax(axis=1)
    options = [(kernel, UPDATES) for kernel in KERNELS]
    metrics, predictions = {}, []
    for group, threshold in (("EO", .716), ("OE", .793)):
        indices = np.flatnonzero((groups == group) & ~weak)
        hits = np.zeros(len(KERNELS) * len(UPDATES), dtype=int)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(indices)
            for fold in np.array_split(order, 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                fold_votes = guesses(x[keep], groups[keep], soft[keep], weak[keep],
                                     x[fold], groups[fold], options)
                hits += [(result == truth[fold]).sum() for result in fold_votes]
        index, update_index = divmod(int(hits.argmax()), len(UPDATES))
        kernel, update = KERNELS[index], UPDATES[update_index]
        mask = qgroups == group
        predicted = classes[next(guesses(x, groups, soft, weak, q[mask], qgroups[mask],
                                         [(kernel, [update])]))]
        subset = [r for r in test if r["category"] == group]
        evaluated = [dict(r, predicted_spin=label, correct=int(label == r["spin"]))
                     for r, label in zip(subset, predicted)]
        predictions.extend(evaluated)
        correct = sum(r["correct"] for r in evaluated)
        metrics[group] = dict(configurations=len(hits), kernel=kernel, update=update,
                              cv_accuracy=hits.max() / (len(SEEDS) * len(indices)),
                              correct=correct, test_rows=len(subset), accuracy=correct / len(subset),
                              reference=threshold, exceeds_reference=correct / len(subset) > threshold)
        print(group, metrics[group], flush=True)
    write_csv("spin_diffusion_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_diffusion_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                     encoding="utf-8")

if __name__ == "__main__":
    main()
