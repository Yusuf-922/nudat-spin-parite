"""Repeat the prior spin ensemble on ten paired random 75/25 splits."""
import json

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_nested_75 import BLENDS, FORESTS, KERNELS, forest, neighborhood
from spin_transfer import coordinates
from spin_weak import candidates
from spin_weak_classifiers import features

SEEDS = tuple(range(59120, 59130))

def evaluate(x, matrix, groups, weak, labels, train, test, group, inner_seed, supported):
    assert not np.intersect1d(train, test).size
    cross = groups != group
    assert supported or not weak[train].any()
    classes = np.array(sorted({label for i in train for label in labels[i]}))
    soft = np.zeros((len(labels), len(classes)))
    soft[train] = [np.isin(classes, labels[i]) for i in train]
    soft[train] /= soft[train].sum(axis=1, keepdims=True)
    eligible = train[~cross[train] & ~weak[train]]
    truth = soft[eligible].argmax(axis=1)
    # The confidence dimension is inert when there are no tentative labels.
    kernels = KERNELS if supported else [k for k in KERNELS if k[-1] == 1.]
    forests = FORESTS if supported else [f for f in FORESTS if f[-1] == 1.]
    shape = len(eligible), len(classes)
    kernel_oof = np.empty((len(kernels), *shape))
    forest_oof = np.empty((len(forests), *shape))

    def kernel(fit, query, config):
        return neighborhood(x[fit], x[query], cross[fit], soft[fit], weak[fit], config)

    def trees(fit, query, config):
        return forest(matrix[config[0]], soft, weak, cross, fit, query, config)

    for fold in np.array_split(np.random.default_rng(inner_seed).permutation(len(eligible)), 4):
        valid = eligible[fold]
        fit = train[~np.isin(train, valid)]
        for i, config in enumerate(kernels):
            kernel_oof[i, fold] = kernel(fit, valid, config)
        for i, config in enumerate(forests):
            forest_oof[i, fold] = trees(fit, valid, config)
    k = (kernel_oof.argmax(axis=2) == truth).sum(axis=1).argmax()
    f = (forest_oof.argmax(axis=2) == truth).sum(axis=1).argmax()
    hits = [((w*forest_oof[f] + (1-w)*kernel_oof[k]).argmax(axis=1) == truth).sum()
            for w in BLENDS]
    weight = BLENDS[int(np.argmax(hits))]
    votes = (1-weight)*kernel(train, test, kernels[k])
    if weight:
        votes += weight*trees(train, test, forests[f])
    return classes[votes.argmax(axis=1)], dict(kernel=kernels[k], forest=forests[f],
                                               forest_weight=weight)

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and candidates(r)]
    assert len(rows) == len({(r["z"], r["n"]) for r in rows})
    x = coordinates(rows)
    groups = np.array([r["category"] for r in rows])
    weak = np.array([not r["spin"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    labels = [candidates(r) for r in rows]
    matrix = {mode: features(x, groups, mode) for mode in ("raw", "shell")}
    scores, predictions, split_rows, models = [], [], [], []
    for repeat, seed in enumerate(SEEDS, 1):
        rng = np.random.default_rng(seed)
        holdout = np.zeros(len(rows), dtype=bool)
        for group in GROUPS:
            for tentative in (False, True):
                indices = np.flatnonzero((groups == group) & (weak == tentative))
                holdout[rng.choice(indices, size=round(len(indices)*.25), replace=False)] = True
        confirmed_train = np.flatnonzero(~holdout & ~weak)
        supported_train = np.flatnonzero(~holdout)
        for i, row in enumerate(rows):
            split_rows.append(dict(repeat=repeat, seed=seed, row_id=row["row_id"],
                                   category=row["category"], tentative=int(weak[i]),
                                   partition="holdout" if holdout[i] else "train"))
        for group in GROUPS:
            test = np.flatnonzero(holdout & ~weak & (groups == group))
            score = dict(repeat=repeat, seed=seed, category=group, test_rows=len(test),
                         confirmed_train=int((groups[confirmed_train] == group).sum()),
                         tentative_support=int(((groups == group) & weak & ~holdout).sum()))
            pair = {}
            for mode, train in (("confirmed", confirmed_train), ("supported", supported_train)):
                guess, model = evaluate(x, matrix, groups, weak, labels, train, test,
                                        group, seed + 20000, mode == "supported")
                pair[mode] = guess
                correct = int((guess == truth[test]).sum())
                score.update({f"{mode}_correct": correct, f"{mode}_accuracy": correct/len(test)})
                models.append(dict(repeat=repeat, category=group, training=mode, **model))
            scores.append(score)
            predictions.extend(dict(repeat=repeat, row_id=rows[i]["row_id"], category=group,
                                    z=rows[i]["z"], n=rows[i]["n"], actual_spin=truth[i],
                                    confirmed_prediction=a, supported_prediction=b)
                               for i, a, b in zip(test, pair["confirmed"], pair["supported"]))
            print(json.dumps(score), flush=True)
    write_csv("spin_repeat_10_scores.csv", scores, list(scores[0]))
    write_csv("spin_repeat_10_predictions.csv", predictions, list(predictions[0]))
    write_csv("spin_repeat_10_splits.csv", split_rows, list(split_rows[0]))
    (ROOT / "spin_repeat_10_settings.json").write_text(json.dumps(models, indent=2) + "\n",
                                                      encoding="utf-8")

if __name__ == "__main__":
    main()
