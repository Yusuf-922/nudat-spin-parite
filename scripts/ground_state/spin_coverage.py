"""Select spin neighborhood settings by odd-nucleon coverage in training."""
import json

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv, ROOT
from spin_transfer import SEEDS, coordinates
from spin_weak import CONFIGS, candidates, score

def coverage(x, groups, weak, query, group):
    same_number = query[:, :1] == x[:, 0]
    same_group = same_number & (groups == group)
    return np.where((same_group & ~weak).any(axis=1), 0,
                    np.where(same_group.any(axis=1), 1, 2))

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS]
    train = [r for r in rows if r["split"] == "train" and candidates(r)]
    test = [r for r in rows if r["split"] == "test" and r["spin"]]
    x, q = coordinates(train), coordinates(test)
    groups = np.array([r["category"] for r in train])
    qgroups = np.array([r["category"] for r in test])
    weak = np.array([not r["spin"] for r in train])
    classes = np.array(sorted({label for row in train for label in candidates(row)}))
    soft = np.array([np.isin(classes, candidates(row)) for row in train], dtype=float)
    soft /= soft.sum(axis=1, keepdims=True)
    truth = soft.argmax(axis=1)
    predictions, metrics = [], {}
    for group, (_, reference) in GROUPS.items():
        indices = np.flatnonzero((groups == group) & ~weak)
        hits = np.zeros((len(CONFIGS), 3), dtype=int)
        counts = np.zeros(3, dtype=int)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(indices)
            for fold in np.array_split(order, 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                covered = coverage(x[keep], groups[keep], weak[keep], x[fold], group)
                correct = np.array(list(score(x[keep], groups[keep], weak[keep],
                                              soft[keep], x[fold], group))) == truth[fold]
                for bucket in range(3):
                    mask = covered == bucket
                    counts[bucket] += mask.sum()
                    hits[:, bucket] += correct[:, mask].sum(axis=1)
        # Shrink each coverage-specific estimate toward its overall CV estimate.
        overall = hits.sum(axis=1) / counts.sum()
        chosen = (hits + 40 * overall[:, None]).argmax(axis=0)
        mask = qgroups == group
        bucket = coverage(x, groups, weak, q[mask], group)
        all_guesses = np.array(list(score(x, groups, weak, soft, q[mask], group)))
        guess = classes[all_guesses[chosen[bucket], np.arange(mask.sum())]]
        subset = [r for r in test if r["category"] == group]
        records = [dict(r, predicted_spin=p, correct=int(p == r["spin"]), coverage=int(c))
                   for r, p, c in zip(subset, guess, bucket)]
        predictions.extend(records)
        correct = sum(r["correct"] for r in records)
        metrics[group] = dict(configurations=len(CONFIGS),
                              settings=[CONFIGS[i] for i in chosen],
                              coverage_cv_counts=counts.tolist(),
                              selected_cv_accuracy=float(hits[chosen, np.arange(3)].sum() / counts.sum()),
                              correct=correct, test_rows=len(records), accuracy=correct / len(records),
                              reference=reference, exceeds_reference=correct / len(records) > reference)
    write_csv("spin_coverage_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_coverage_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
