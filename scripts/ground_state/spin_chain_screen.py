"""Compare chain smoothing and kernel voting with nested training folds."""
import argparse

import numpy as np

from spin_chain import SETTINGS, predict_all
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_repeat_kernel import distributions
from spin_transfer import coordinates

def comparison(x, groups, soft, train, valid, group):
    chain = predict_all(x[train], groups[train], soft[train], x[valid], group)
    kernel = np.array([p.argmax(axis=1) for p in distributions(
        x[train], soft[train], groups[train], x[valid], group)])
    return chain, kernel

def evaluate(x, groups, truth, train, test, group, seed):
    classes, labels = np.unique(truth[train], return_inverse=True)
    own = np.flatnonzero(groups[train] == group)
    x_train, g_train = x[train], groups[train]
    soft = np.eye(len(classes))[labels]
    scores = None
    inner_folds = np.array_split(np.random.default_rng(seed).permutation(own), 5)
    for valid in inner_folds:
        fit = np.flatnonzero(~np.isin(np.arange(len(train)), valid))
        predictions = comparison(x_train, g_train, soft, fit, valid, group)
        hits = [(p == labels[valid]).sum(axis=1) for p in predictions]
        scores = hits if scores is None else [a + b for a, b in zip(scores, hits)]
    chain, kernel = scores
    smooth = np.array([s[-1] > 0 for s in SETTINGS])
    best = int(np.where(smooth, chain, -1).argmax())
    result = dict(chain_cv=chain[best]/len(own), kernel_cv=kernel.max()/len(own),
                  gain=(chain[best]-kernel.max())/len(own), setting=SETTINGS[best])
    if len(test):
        guess = predict_all(x_train, g_train, soft, x[test], group)[best]
        return result, classes[guess]
    return result, None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x, truth = coordinates(rows), np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    split = read("spin_repeat_10_splits")
    report, predictions = [], []
    for repeat in range(1, 11 if test_mode else 4):
        partition = {r["row_id"]:r["partition"] for r in split if r["repeat"]==str(repeat)
                     and r["tentative"]=="0"}
        assert set(partition) == set(index)
        train = np.array([i for k,i in index.items() if partition[k]=="train"])
        for g in GROUPS if test_mode else ("EO",):
            test = np.array([i for k,i in index.items()
                             if test_mode and partition[k]=="holdout" and groups[i]==g], dtype=int)
            stats, guess = evaluate(x, groups, truth, train, test, g, 86100+repeat)
            record = dict(repeat=repeat, category=g, **stats)
            if test_mode:
                correct = int((guess == truth[test]).sum())
                record.update(correct=correct, test_rows=len(test), accuracy=correct/len(test))
                predictions.extend(dict(repeat=repeat, category=g, row_id=rows[i]["row_id"],
                                        actual_spin=truth[i], predicted_spin=p)
                                   for i,p in zip(test, guess))
            report.append(record)
            print(record, flush=True)
    if test_mode:
        write_csv("spin_chain_10_predictions.csv", predictions, list(predictions[0]))
    write_csv("spin_chain_10_scores.csv" if test_mode else "spin_chain_screen.csv",
              report, list(report[0]))

if __name__ == "__main__":
    main()
