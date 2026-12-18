"""Mix shell-neighborhood votes and a small tree ensemble."""
import argparse
from itertools import product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS, structure
from spin_weak_classifiers import ExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier

FORESTS = list(product(("extra", "random"), (1, 3), (0., .35), (False, True)))
WEIGHTS = (0., .1, .25, .45, .7, 1.)

def tree_votes(inputs, groups, labels, fit, query, target, option, count):
    kind, leaf, transfer, derived = option
    same = groups[fit] == target
    keep = same | (transfer > 0)
    weight = np.where(same[keep], 1., transfer)
    model_type = ExtraTreesClassifier if kind == "extra" else RandomForestClassifier
    model = model_type(n_estimators=64, min_samples_leaf=leaf, max_features=1.,
                       random_state=1153)
    data = inputs[int(derived)]
    model.fit(data[fit[keep]], labels[fit[keep]], sample_weight=weight)
    p = np.zeros((len(query), count))
    p[:, model.classes_] = model.predict_proba(data[query])
    return p

def evaluate(x, groups, truth, train, query, target, seed):
    classes, codes = np.unique(truth[train], return_inverse=True)
    labels = np.full(len(x), -1)
    labels[train] = codes
    count = len(classes)
    onehot = np.eye(count)
    _, filling, product, valence = structure(x)
    raw = np.column_stack((x, groups=="OE"))
    inputs = (raw, np.column_stack((raw, filling, product, valence, x[:,0]-x[:,1])))
    own = train[groups[train] == target]
    kernel = np.empty((len(PARAMS)*len(SHAPES), len(own), count))
    forest = np.empty((len(FORESTS), len(own), count))
    order = np.random.default_rng(seed).permutation(len(own))
    for fold in np.array_split(order, 5):
        valid = own[fold]
        fit = train[~np.isin(train, valid)]
        kernel[:, fold] = list(votes(x[fit], groups[fit], onehot[labels[fit]],
                                     x[valid], target, PARAMS, True))
        for i, option in enumerate(FORESTS):
            forest[i, fold] = tree_votes(inputs, groups, labels, fit, valid, target, option, count)
    actual = labels[own]
    chosen, baseline, _ = select(kernel, actual)
    base = kernel[chosen].mean(axis=0)
    candidates = [(int((((1-w)*base+w*p).argmax(axis=1)==actual).sum()), i, w)
                  for i,p in enumerate(forest) for w in WEIGHTS]
    hits, i, weight = max(candidates, key=lambda item:(item[0], -item[2]))
    report = dict(kernel_cv=baseline/len(own), blended_cv=hits/len(own),
                  gain=(hits-baseline)/len(own), forest=FORESTS[i], weight=weight)
    if not len(query):
        return report, None
    outcome = np.zeros((len(query), count))
    if weight < 1:
        selected = set(chosen)
        kernel_votes = votes(x[train],groups[train],onehot[codes],x[query],target,PARAMS,True)
        outcome += (1-weight)*sum(p for j,p in enumerate(kernel_votes) if j in selected)/len(chosen)
    if weight:
        outcome += weight*tree_votes(inputs,groups,labels,train,query,target,FORESTS[i],count)
    return report, classes[outcome.argmax(axis=1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    x, truth = coordinates(rows), np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    records, predictions = [], []
    for repeat in range(1,11 if test_mode else 4):
        parts = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                 and r["tentative"]=="0"}
        assert set(parts)==set(index)
        train = np.array([i for key,i in index.items() if parts[key]=="train"])
        for group in GROUPS if test_mode else ("EO",):
            test = np.array([i for key,i in index.items() if test_mode and parts[key]=="holdout"
                             and groups[i]==group],dtype=int)
            assert not np.intersect1d(train,test).size
            report, guess = evaluate(x,groups,truth,train,test,group,86100+repeat)
            record = dict(repeat=repeat,category=group,**report)
            if test_mode:
                correct = int((guess==truth[test]).sum())
                record.update(correct=correct,test_rows=len(test),accuracy=correct/len(test))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,guess))
            records.append(record)
            print(record,flush=True)
    write_csv("spin_forest_blend_10_scores.csv" if test_mode else "spin_forest_blend_screen.csv",
              records,list(records[0]))
    if test_mode:
        write_csv("spin_forest_blend_10_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()
