"""Blend physical and coordinate-only votes on the same training folds."""
import argparse
from itertools import product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_adaptive import SETTINGS, distances
from spin_physical_screen import measurements
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

CANDIDATES = tuple(product(((0,), (2,), (3,), (0,2), (1,3), (2,3)), (1.5, 4.)))
WEIGHTS = (.2, .45, .7, 1.)

def selected_votes(args, options, chosen, extra=None):
    selected = set(chosen)
    predictions = votes(*args, options, True, extra_distance=extra)
    return sum(p for i,p in enumerate(predictions) if i in selected)/len(selected)

def screen(x, raw, groups, truth, train, query, target, seed):
    classes, code = np.unique(truth[train], return_inverse=True)
    onehot = np.eye(len(classes))[code]
    own = np.flatnonzero(groups[train] == target)
    base = np.empty((len(PARAMS)*len(SHAPES), len(own), len(classes)))
    physical = np.empty((len(CANDIDATES),len(SETTINGS)*len(SHAPES),len(own),len(classes)))
    order = np.random.default_rng(seed).permutation(len(own))
    for fold in np.array_split(order,5):
        valid = own[fold]
        fit = ~np.isin(np.arange(len(train)),valid)
        fit_rows, valid_rows = train[fit], train[valid]
        args = x[fit_rows], groups[fit_rows], onehot[fit], x[valid_rows], target
        base[:,fold] = list(votes(*args,PARAMS,True))
        for i,(subset,strength) in enumerate(CANDIDATES):
            correction = distances(raw,fit_rows,valid_rows,subset,strength)
            physical[i,:,fold,:] = np.array(list(votes(*args,SETTINGS,True,
                                                       extra_distance=correction))).transpose(1,0,2)
    actual = code[own]
    selected, baseline, _ = select(base,actual)
    regular = base[selected].mean(axis=0)
    winners = []
    for i, p in enumerate(physical):
        chosen,_,_ = select(p,actual)
        model = p[chosen].mean(axis=0)
        hit,weight = max(((int((((1-w)*regular+w*model).argmax(axis=1)==actual).sum()), w)
                          for w in WEIGHTS),key=lambda a:(a[0],-a[1]))
        winners.append((hit,i,weight,chosen))
    hits, index, weight, chosen = max(winners,key=lambda row:(row[0],-row[2]))
    subset,strength = CANDIDATES[index]
    result = dict(cv=hits/len(own), baseline_cv=baseline/len(own), gain=(hits-baseline)/len(own),
                  subset=subset, strength=strength, physical_weight=weight, models=len(chosen))
    if not len(query):
        return result, None
    args = x[train], groups[train], onehot, x[query], target
    correction = distances(raw,train,query,subset,strength)
    score = (1-weight)*selected_votes(args,PARAMS,selected)
    score += weight*selected_votes(args,SETTINGS,chosen,correction)
    return result, classes[score.argmax(axis=1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",action="store_true")
    pilot = parser.parse_args().pilot
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x,raw = coordinates(rows), measurements(rows)
    groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    split = read("spin_repeat_10_splits")
    report,predictions = [],[]
    for repeat in (1,2):
        partition = {r["row_id"]:r["partition"] for r in split if r["repeat"]==str(repeat)
                     and r["tentative"]=="0"}
        assert set(partition)==set(index)
        train = np.array([i for k,i in index.items() if partition[k]=="train"])
        for group in GROUPS:
            query = np.array([i for k,i in index.items() if pilot and partition[k]=="holdout"
                              and groups[i]==group],dtype=int)
            assert not np.intersect1d(train,query).size
            result, pred = screen(x,raw,groups,truth,train,query,group,86100+repeat)
            result.update(repeat=repeat,category=group)
            if pilot:
                correct = int((pred==truth[query]).sum())
                result.update(correct=correct,total=len(query),accuracy=correct/len(query))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(query,pred))
            report.append(result)
            print(result,flush=True)
    write_csv("spin_physical_mix_pilot.csv" if pilot else "spin_physical_mix_screen.csv",
              report,list(report[0]))
    if predictions:
        write_csv("spin_physical_mix_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
