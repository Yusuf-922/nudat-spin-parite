"""Infer spin along chains with fixed odd-nucleon number."""
import json
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_transfer import SEEDS, coordinates
from spin_weak import GAPS, candidates

SETTINGS = list(product((2., 5., 10.), (2., 5., 12.), (0., .35),
                        (.0, .25, .65, 1.25)))

def chain_path(emission, penalty):
    """Find the spin sequence with maximum local support and change penalty."""
    scores = emission[0]
    links = np.empty_like(emission, dtype=int)
    classes = np.arange(len(scores))
    for i in range(1, len(emission)):
        best = scores.argmax()
        switch = scores[best] - penalty[i]
        links[i] = np.where(scores >= switch, classes, best)
        scores = emission[i] + np.maximum(scores, switch)
    path = np.empty(len(emission), dtype=int)
    path[-1] = scores.argmax()
    for i in range(len(emission)-1, 0, -1):
        path[i-1] = links[i, path[i]]
    return path

def predict_all(x, groups, votes, query, target):
    other = groups != target
    train_shell = np.searchsorted(GAPS, x[:, 0], side="right")
    predictions = np.empty((len(SETTINGS), len(query)), dtype=int)
    for odd in np.unique(query[:, 0]):
        mask = query[:, 0] == odd
        low, high = min(x[:, 1].min(), query[mask, 1].min()), max(
            x[:, 1].max(), query[mask, 1].max())
        chain = np.arange(low, high + 1, 2)
        query_index = (query[mask, 1]-low) // 2
        odd_distance = abs(x[:, 0] - odd)
        odd_distance = odd_distance + 4 * abs(
            train_shell - np.searchsorted(GAPS, odd, side="right"))
        even_distance = abs(chain[:, None] - x[:, 1])
        shell = np.searchsorted(GAPS, chain, side="right")
        transition = np.r_[1., np.where(shell[1:] == shell[:-1], 1., .35)]
        cached = {}
        for i, (width, ratio, transfer, penalty) in enumerate(SETTINGS):
            key = (width, ratio, transfer)
            if key not in cached:
                with np.errstate(divide="ignore"):
                    log_weight = -(ratio * odd_distance + even_distance) / width
                    log_weight += np.log(np.where(other, transfer, 1.))
                weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
                cached[key] = (weight @ votes) / weight.sum(axis=1, keepdims=True)
            path = chain_path(cached[key], penalty * transition)
            predictions[i, mask] = path[query_index]
    return predictions

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS]
    train = [r for r in rows if r["split"] == "train" and candidates(r)]
    test = [r for r in rows if r["split"] == "test" and r["spin"]]
    x, query = coordinates(train), coordinates(test)
    groups = np.array([r["category"] for r in train])
    query_groups = np.array([r["category"] for r in test])
    classes = np.array(sorted({label for r in train for label in candidates(r)}))
    soft = np.array([np.isin(classes, candidates(r)) for r in train], dtype=float)
    soft /= soft.sum(axis=1, keepdims=True)
    truth = soft.argmax(axis=1)
    predictions, metrics = [], {}
    for group, (_, threshold) in GROUPS.items():
        indices = np.flatnonzero((groups == group) & np.array([bool(r["spin"]) for r in train]))
        hits = np.zeros(len(SETTINGS), dtype=int)
        for seed in SEEDS:
            for fold in np.array_split(np.random.default_rng(seed).permutation(indices), 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                guess = predict_all(x[keep], groups[keep], soft[keep], x[fold], group)
                hits += (guess == truth[fold]).sum(axis=1)
        best = int(hits.argmax())
        predicted = classes[predict_all(x, groups, soft, query[query_groups == group], group)[best]]
        subset = [r for r in test if r["category"] == group]
        evaluated = [dict(r, predicted_spin=label, correct=int(label == r["spin"]))
                     for r, label in zip(subset, predicted)]
        predictions.extend(evaluated)
        correct = sum(r["correct"] for r in evaluated)
        metrics[group] = dict(configurations=len(SETTINGS), selected=SETTINGS[best],
                              cv_accuracy=hits[best]/(len(SEEDS)*len(indices)),
                              correct=correct, test_rows=len(subset), accuracy=correct/len(subset),
                              reference=threshold, exceeds_reference=correct/len(subset)>threshold)
        print(group, metrics[group], flush=True)
    write_csv("spin_chain_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_chain_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                  encoding="utf-8")

if __name__ == "__main__":
    main()
