"""Screen measured features as distance corrections to the current adaptive model."""
import argparse
from itertools import combinations, product

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import FIELDS, measurements, scales
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

SUBSETS = [s for n in (1, 2, 4) for s in combinations(range(4), n)]
SETTINGS = [p for p in PARAMS if p[0] in (2., 5.) and p[1] in (5., 12.)
            and p[2] == .35 and p[4] in (4., 12.)]
EXTRAS = list(product(SUBSETS, (.75, 2.5, 6.)))

def distances(raw, fit, query, subset, strength):
    f = scales(raw[:,subset], fit)
    difference = abs(f[query,None] - f[fit])
    return strength*np.nan_to_num(difference,nan=0.).sum(axis=2)/len(subset)

def train_predictions(x, group, y, raw, train, own, target, repeat):
    count = y[train].max()+1
    labels = np.eye(count)
    inner = np.random.default_rng(86100+repeat).permutation(len(own))
    baseline = np.empty((len(PARAMS)*len(SHAPES),len(own),count))
    hits = np.zeros((len(EXTRAS),len(SETTINGS)*len(SHAPES)),dtype=int)
    for fold in np.array_split(inner,5):
        fit, valid = train[~np.isin(train,own[fold])],own[fold]
        args = x[fit],group[fit],labels[y[fit]],x[valid],target
        baseline[:,fold] = list(votes(*args,PARAMS,True))
        for i,(subset, strength) in enumerate(EXTRAS):
            extra = distances(raw,fit,valid,subset,strength)
            guess = votes(*args,SETTINGS,extra_distance=extra)
            hits[i] += [(v==y[valid]).sum() for v in guess]
    _, ref, _ = select(baseline,y[own])
    return hits, ref

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    raw = measurements(rows)
    x = coordinates(rows)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report, predictions = [], []
    shortlist = {}
    if pilot:
        prior = read("spin_physical_adaptive_screen")
        for target in GROUPS:
            rank = []
            for i in range(len(EXTRAS)):
                scores = [float(r["gain"]) for r in prior
                          if r["category"]==target and int(r["extra_id"])==i]
                if len(scores)==2 and min(scores)>=-.025 and np.mean(scores)>=-.01:
                    rank.append((np.mean(scores),i))
            seen = set()
            shortlist[target] = []
            for _,i in sorted(rank,reverse=True):
                subset,_ = EXTRAS[i]
                if subset not in seen:
                    seen.add(subset)
                    shortlist[target].append(i)
                if len(seen)==4:
                    break
    for repeat in (1,2):
        part = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                and r["tentative"]=="0"}
        assert set(part)==set(index)
        train = np.array([i for rid,i in index.items() if part[rid]=="train"])
        classes,encoded = np.unique(truth[train],return_inverse=True)
        y = np.full(len(rows),-1)
        y[train] = encoded
        for target in GROUPS:
            own = train[group[train]==target]
            if pilot:
                query = np.array([i for rid,i in index.items() if part[rid]=="holdout"
                                  and group[i]==target])
                assert not np.intersect1d(train,query).size
                for i in shortlist[target]:
                    subset,strength = EXTRAS[i]
                    result, = [r for r in prior if r["repeat"]==str(repeat)
                               and r["category"]==target and int(r["extra_id"])==i]
                    k,j = divmod(int(result["setting"]),len(SHAPES))
                    extra = distances(raw,train,query,subset,strength)
                    scores = votes(x[train],group[train],np.eye(len(classes))[encoded],x[query],
                                   target,[SETTINGS[k]],extra_distance=extra)
                    guess = classes[next(p for n,p in enumerate(scores) if n==j)]
                    hits = int((guess==truth[query]).sum())
                    report.append(dict(repeat=repeat,category=target,extra_id=i,
                                       features="+".join(FIELDS[a] for a in subset),
                                       strength=strength,correct=hits,total=len(query),
                                       accuracy=hits/len(query)))
                    predictions.extend(dict(repeat=repeat,category=target,extra_id=i,
                                            row_id=rows[k]["row_id"],actual_spin=truth[k],predicted_spin=p)
                                       for k,p in zip(query,guess))
                continue
            hits, baseline = train_predictions(x,group,y,raw,train,own,target,repeat)
            for i,(subset,strength) in enumerate(EXTRAS):
                option = int(hits[i].argmax())
                report.append(dict(repeat=repeat,category=target,extra_id=i,
                                   features="+".join(FIELDS[a] for a in subset),strength=strength,
                                   setting=option,cv=hits[i,option]/len(own),
                                   baseline=baseline/len(own),gain=(hits[i,option]-baseline)/len(own)))
            print(repeat,target,len(EXTRAS)*len(SETTINGS)*len(SHAPES),
                  int(hits.max()),baseline,len(own),flush=True)
    if report:
        write_csv("spin_physical_adaptive_pilot.csv" if pilot else "spin_physical_adaptive_screen.csv",
                  report,list(report[0]))
    if predictions:
        write_csv("spin_physical_adaptive_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
