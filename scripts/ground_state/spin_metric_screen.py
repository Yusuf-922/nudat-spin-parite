"""Learn neighborhood weights using only confirmed spins in the training data."""
import argparse

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_repeat_kernel import distributions
from spin_transfer import coordinates
from spin_weak_classifiers import GAPS
from scipy.optimize import minimize

BASE = np.array([1.0, .3, .75, .3, .12, .12, 1.])
PENALTIES = (.003, .02, .12)

def pair_features(query, train, query_groups, train_groups):
    delta = (query[:, None, :] - train) / 2
    gap = abs(delta)
    shells = abs(np.searchsorted(GAPS, query[:, None, :], side="right") -
                 np.searchsorted(GAPS, train, side="right"))
    return np.stack((gap[:,:,0], gap[:,:,1], shells[:,:,0], shells[:,:,1],
                     abs(delta.sum(axis=2)), abs(delta[:,:,0]-delta[:,:,1]),
                     query_groups[:,None] != train_groups), axis=2)

def probabilities(distance):
    weight = np.exp(distance - distance.max(axis=1, keepdims=True))
    return weight / weight.sum(axis=1, keepdims=True)

def fit_weights(features, truth, group, target, penalty):
    own = np.flatnonzero(group == target)
    matrix = features[own]
    same = truth[own,None] == truth
    i = np.arange(len(own))
    same[i,own] = False
    useful = same.any(axis=1)
    matrix, same, own = matrix[useful], same[useful], own[useful]
    i = np.arange(len(own))
    def loss(weights):
        logits = -matrix @ weights
        logits[i,own] = -np.inf
        p = probabilities(logits)
        hits = (p*same).sum(axis=1)
        conditional = p*same / hits[:,None].clip(1e-30)
        difference = weights - BASE
        gradient = np.einsum("ij,ijk->k", conditional-p, matrix) / len(own)
        return (-np.log(hits.clip(1e-30)).mean() + penalty*(difference@difference),
                gradient + 2*penalty*difference)
    result = minimize(loss, BASE, jac=True, bounds=[(.0001,6.)]*len(BASE),
                      method="L-BFGS-B", options={"maxiter":90})
    return result.x

def assess(x, y, groups, train, query, group, seed):
    labels, codes = np.unique(y[train],return_inverse=True)
    one_hot = np.eye(len(labels))[codes]
    matrix = pair_features(x[train],x[train],groups[train],groups[train])
    own = np.flatnonzero(groups[train] == group)
    order = np.random.default_rng(seed).permutation(own)
    learned = np.zeros(len(PENALTIES),dtype=int)
    baseline = None
    for valid in np.array_split(order,4):
        fit = np.flatnonzero(~np.isin(np.arange(len(train)),valid))
        fit_matrix = matrix[fit[:,None],fit]
        prediction_matrix = matrix[valid[:,None],fit]
        for i,penalty in enumerate(PENALTIES):
            w = fit_weights(fit_matrix,codes[fit],groups[train[fit]],group,penalty)
            p = probabilities(-prediction_matrix@w) @ one_hot[fit]
            learned[i] += (p.argmax(axis=1)==codes[valid]).sum()
        guesses = distributions(x[train[fit]],one_hot[fit],groups[train[fit]],x[train[valid]],group)
        counts = np.array([(p.argmax(axis=1)==codes[valid]).sum() for p in guesses])
        baseline = counts if baseline is None else baseline + counts
    best = int(learned.argmax())
    info = dict(learned_cv=learned[best]/len(own),kernel_cv=baseline.max()/len(own),
                gain=(learned[best]-baseline.max())/len(own),penalty=PENALTIES[best])
    if not len(query):
        return info, []
    w = fit_weights(matrix,codes,groups[train],group,PENALTIES[best])
    query_matrix = pair_features(x[query],x[train],groups[query],groups[train])
    p = probabilities(-query_matrix@w) @ one_hot
    return dict(info,weights=w.tolist()),labels[p.argmax(axis=1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    test = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    lookup = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(lookup)==len(rows)==len({(r["z"],r["n"]) for r in rows})
    x = coordinates(rows)
    y = np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report,predictions = [],[]
    for repeat in range(1,11 if test else 4):
        partition = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                     and r["tentative"]=="0"}
        assert set(partition)==set(lookup)
        train = np.array([i for r,i in lookup.items() if partition[r]=="train"])
        for g in GROUPS if test else ("EO",):
            query = np.array([i for r,i in lookup.items()
                              if test and partition[r]=="holdout" and groups[i]==g],dtype=int)
            assert not np.intersect1d(train,query).size
            stats,guess = assess(x,y,groups,train,query,g,72350+repeat)
            row = dict(repeat=repeat,category=g,**stats)
            if test:
                count = int((guess==y[query]).sum())
                row.update(correct=count,test_rows=len(query),accuracy=count/len(query))
                predictions.extend(dict(repeat=repeat,category=g,row_id=rows[i]["row_id"],
                                        actual_spin=y[i],predicted_spin=p) for i,p in zip(query,guess))
            report.append(row)
            print(row,flush=True)
    if test:
        write_csv("spin_metric_10_predictions.csv",predictions,list(predictions[0]))
    write_csv("spin_metric_10_scores.csv" if test else "spin_metric_screen.csv",report,list(report[0]))

if __name__=="__main__":
    main()
