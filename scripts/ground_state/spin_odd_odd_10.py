"""Evaluate the two leading spin classifiers on odd-odd ground states."""
from collections import Counter

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import read
from spin_model import write_csv
from spin_repeat_kernel import fit_predict
from spin_valence_screen import PARAMS

def adaptive(x, groups, truth, train, test, seed):
    classes, encoded = np.unique(truth[train], return_inverse=True)
    onehot = np.eye(len(classes))[encoded]
    order = np.random.default_rng(seed).permutation(len(train))
    oof = np.empty((len(PARAMS)*len(SHAPES), len(train), len(classes)))
    for valid in np.array_split(order, 5):
        keep = ~np.isin(np.arange(len(train)), valid)
        fit = train[keep]
        oof[:, valid] = list(votes(x[fit], groups[fit], onehot[keep], x[train[valid]],
                                   "OO", PARAMS, True))
    chosen, _, _ = select(oof, encoded)
    selected = set(chosen)
    full = votes(x[train], groups[train], onehot, x[test], "OO", PARAMS, True)
    return classes[sum(p for i,p in enumerate(full) if i in selected).argmax(axis=1)]

def main():
    rows = [r for r in read("labels") if r["category"] == "OO" and r["spin"]]
    x = np.array([(int(r["z"]), int(r["n"])) for r in rows])
    assert len(rows) == len({tuple(v) for v in x})
    assert all((x % 2 == 1).all(axis=1))
    assert all(float(r["level_order"]) == 1 and float(r["level_energy_keV"]) == 0 for r in rows)
    truth = np.array([r["spin"] for r in rows])
    groups = np.array(["OO"] * len(rows))
    scores, predictions = [], []
    for repeat, seed in enumerate(range(59120, 59130), 1):
        test = np.sort(np.random.default_rng(seed).choice(len(rows), round(.25*len(rows)), replace=False))
        train = np.flatnonzero(~np.isin(np.arange(len(rows)), test))
        assert not np.intersect1d(train,test).size
        kernel, _ = fit_predict(x, groups, truth, train, test, "OO", 86100+repeat)
        ensemble = adaptive(x, groups, truth, train, test, 86100+repeat)
        mode = Counter(truth[train]).most_common(1)[0][0]
        scores.append(dict(repeat=repeat, seed=seed, training=len(train), test=len(test),
                           kernel_correct=int((kernel==truth[test]).sum()),
                           adaptive_correct=int((ensemble==truth[test]).sum()),
                           majority_correct=int((mode==truth[test]).sum())))
        predictions.extend(dict(repeat=repeat,row_id=rows[i]["row_id"],z=x[i,0],n=x[i,1],
                                actual_spin=truth[i],kernel_prediction=a,
                                adaptive_prediction=b,majority_prediction=mode)
                           for i,a,b in zip(test,kernel,ensemble))
        print(scores[-1], flush=True)
    write_csv("spin_odd_odd_10_scores.csv", scores, list(scores[0]))
    write_csv("spin_odd_odd_10_predictions.csv", predictions, list(predictions[0]))

if __name__ == "__main__":
    main()
