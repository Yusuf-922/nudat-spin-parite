"""Benchmark boosted trees and local voting on the locked ten spin splits."""
import argparse
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_repeat_kernel import distributions, OPTIONS
from spin_transfer import coordinates
from spin_weak_classifiers import features
from sklearn.ensemble import HistGradientBoostingClassifier

CONFIGS = list(product(("raw", "shell", "valence"), (7, 15), (4, 9), (.09,)))
BLENDS = (0., .25, .5, .75, 1.)

def boost(matrix, y, train, query, config, count):
    mode, leaves, minimum, rate = config
    model = HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=leaves,
                                           min_samples_leaf=minimum, learning_rate=rate,
                                           l2_regularization=.4, early_stopping=False)
    model.fit(matrix[mode][train], y[train])
    p = np.zeros((len(query), count))
    p[:, model.classes_] = model.predict_proba(matrix[mode][query])
    return p

def evaluate(x, matrix, y, group, train, test, target, seed):
    classes, labels = np.unique(y[train], return_inverse=True)
    count = len(classes)
    encoded = np.full(len(y), -1)
    encoded[train] = labels
    target_train = train[group[train] == target]
    ordered = np.random.default_rng(seed).permutation(len(target_train))
    tree_oof = np.empty((len(CONFIGS), len(ordered), count))
    kernel_oof = np.empty((len(OPTIONS), len(ordered), count))
    for fold in np.array_split(ordered, 4):
        valid = target_train[fold]
        own_fit = target_train[~np.isin(target_train, valid)]
        all_fit = train[~np.isin(train, valid)]
        for i, option in enumerate(CONFIGS):
            tree_oof[i, fold] = boost(matrix, encoded, own_fit, valid, option, count)
        soft = np.eye(count)[encoded[all_fit]]
        kernel_oof[:, fold] = np.array(list(distributions(
            x[all_fit], soft, group[all_fit], x[valid], target)))
    actual = encoded[target_train]
    trees = int((tree_oof.argmax(axis=2) == actual).sum(axis=1).argmax())
    counts = (kernel_oof.argmax(axis=2) == actual).sum(axis=1)
    loss = -np.log(np.maximum(kernel_oof[:, np.arange(len(actual)), actual], 1e-8)).sum(axis=1)
    order = np.lexsort((loss, -counts))
    sizes = (1, 5, 15, 40)
    candidates = []
    for size in sizes:
        averaged = kernel_oof[order[:size]].mean(axis=0)
        for weight in BLENDS:
            p = weight * tree_oof[trees] + (1-weight) * averaged
            candidates.append(((p.argmax(axis=1) == actual).sum(), size, weight))
    hits, size, weight = max(candidates, key=lambda row: row[0])
    kernel_hits = max(row[0] for row in candidates if row[2] == 0)
    if not len(test):
        return [], CONFIGS[trees], weight, size, hits/len(actual), kernel_hits/len(actual)
    p = np.zeros((len(test), count))
    if weight:
        p += weight * boost(matrix, encoded, target_train, test, CONFIGS[trees], count)
    if weight < 1:
        chosen = set(order[:size])
        votes = distributions(x[train], np.eye(count)[labels], group[train], x[test], target)
        p += (1-weight) * sum(v for i,v in enumerate(votes) if i in chosen) / size
    return classes[p.argmax(axis=1)], CONFIGS[trees], weight, size, hits/len(actual), kernel_hits/len(actual)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", action="store_true")
    screen = parser.parse_args().screen
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"],r["n"]) for r in rows})
    x, y = coordinates(rows), np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    matrix = {mode:features(x, groups, mode) for mode in ("raw", "shell")}
    odd, even = x.T
    shell = np.array([0, 2, 8, 20, 28, 50, 82, 126, 184])
    gaps = abs(x[:,:,None]-shell).min(axis=2)
    matrix["valence"] = np.column_stack((matrix["shell"], odd+even, gaps, gaps.prod(axis=1)))
    splits = read("spin_repeat_10_splits")
    records, predictions = [], []
    for repeat in range(1, 4 if screen else 11):
        parts = {part:np.array([index[r["row_id"]] for r in splits if r["repeat"]==str(repeat)
                               and r["tentative"]=="0" and r["partition"]==part])
                 for part in ("train","holdout")}
        train, test = parts.values()
        assert not np.intersect1d(train,test).size and len(train)+len(test)==len(rows)
        for g in (("EO",) if screen else GROUPS):
            query = test[groups[test]==g]
            if screen:
                query = np.empty(0, dtype=int)
            guess, config, weight, size, cv, kernel_cv = evaluate(
                x, matrix, y, groups, train, query, g, 72350 + repeat)
            if screen:
                record = dict(repeat=repeat, cv_accuracy=cv, kernel_cv=kernel_cv,
                              gain=cv-kernel_cv, boost_weight=weight, config=config)
                records.append(record)
                print(record, flush=True)
                continue
            correct = int((guess == y[query]).sum())
            record = dict(repeat=repeat, category=g, correct=correct,test_rows=len(query),
                          accuracy=correct/len(query),cv_accuracy=cv,boost_config=config,
                          boost_weight=weight,kernels=size)
            records.append(record)
            predictions.extend(dict(repeat=repeat,category=g,row_id=rows[i]["row_id"],
                                    actual_spin=y[i],predicted_spin=p) for i,p in zip(query,guess))
            print(record,flush=True)
    if screen:
        write_csv("spin_boost_screen.csv", records, list(records[0]))
        return
    write_csv("spin_repeat_boost_scores.csv",records,list(records[0]))
    write_csv("spin_repeat_boost_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()

