"""Evaluate adaptive bandwidth and short-range cutoff for shell-based spin votes."""
import argparse
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS, structure

SHAPES = ((1., 0), (1.5, 0), (2., 0), (1., 4), (1., 8),
          (2., 4), (2., 8), (1., -5), (1., -12))

def votes(x, groups, y, q, target, options, return_probabilities=False, sample_weight=None, excluded_columns=None, extra_distance=None):
    a, fill, valence, _ = structure(x)
    b, qfill, qvalence, _ = structure(q)
    diff = abs(q[:,None] - x)
    crosses = abs(b[:,None] - a)
    fill_distance = abs(qfill[:,None] - fill).sum(axis=2)
    product_distance = abs(qvalence[:,None] - valence) / 4
    descriptors = dict(fill=fill_distance, product=product_distance,
                       both=fill_distance+product_distance)
    for width, ratio, transfer, barrier, strength, mode in options:
        distance = (diff + barrier*crosses) @ [ratio, 1.]
        distance += strength*descriptors[mode]
        if extra_distance is not None:
            distance += extra_distance
        with np.errstate(divide="ignore"):
            prior = np.log(np.where(groups == target, 1., transfer))
            if sample_weight is not None:
                prior += np.log(sample_weight)
        if excluded_columns is not None:
            prior = np.broadcast_to(prior, distance.shape).copy()
            prior[np.arange(len(q)), excluded_columns] = -np.inf
        eligible = np.where(np.isfinite(prior), distance, np.inf)
        for exponent, neighbors in SHAPES:
            scale = width
            if neighbors > 0:
                local = np.partition(eligible, neighbors-1, axis=1)[:,neighbors-1]
                scale = (np.sqrt(width*np.maximum(local/2, 1.)))[:,None]
            logw = -(distance/scale)**exponent + prior
            if neighbors < 0:
                cutoff = np.partition(eligible, -neighbors-1, axis=1)[:,-neighbors-1]
                logw = np.where(eligible <= cutoff[:,None], logw, -np.inf)
            weight = np.exp(logw - logw.max(axis=1,keepdims=True))
            score = weight @ y
            if return_probabilities:
                yield score / weight.sum(axis=1, keepdims=True)
            else:
                yield score.argmax(axis=1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x, truth = coordinates(rows), np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    split = read("spin_repeat_10_splits")
    records, predictions = [], []
    for repeat in range(1, 11 if test_mode else 4):
        partition = {r["row_id"]:r["partition"] for r in split if r["repeat"]==str(repeat)
                     and r["tentative"]=="0"}
        assert set(partition)==set(index)
        train = np.array([i for key,i in index.items() if partition[key]=="train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        soft = np.eye(len(classes))[encoded]
        for group in GROUPS if test_mode else ("EO",):
            own = np.flatnonzero(groups[train]==group)
            hits = np.zeros(len(PARAMS)*len(SHAPES),dtype=int)
            order = np.random.default_rng(86100+repeat).permutation(own)
            for fold in np.array_split(order, 5):
                fit = ~np.isin(np.arange(len(train)),fold)
                results = votes(x[train[fit]],groups[train[fit]],soft[fit],x[train[fold]],group,PARAMS)
                hits += [(v==encoded[fold]).sum() for v in results]
            best = int(hits.argmax())
            k,j = divmod(best,len(SHAPES))
            baseline = hits[::len(SHAPES)].max()
            record = dict(repeat=repeat,category=group,cv_accuracy=hits[best]/len(own),
                          valence_cv=baseline/len(own),gain=(hits[best]-baseline)/len(own),
                          settings=PARAMS[k],shape=SHAPES[j])
            if test_mode:
                query = np.array([i for key,i in index.items()
                                  if partition[key]=="holdout" and groups[i]==group])
                assert not np.intersect1d(train,query).size
                output = votes(x[train],groups[train],soft,x[query],group,[PARAMS[k]])
                guess = classes[next(v for i,v in enumerate(output) if i==j)]
                correct = int((guess==truth[query]).sum())
                record.update(correct=correct,test_rows=len(query),accuracy=correct/len(query))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(query,guess))
            records.append(record)
            print(record,flush=True)
    write_csv("spin_adaptive_10_scores.csv" if test_mode else "spin_adaptive_screen.csv",
              records,list(records[0]))
    if test_mode:
        write_csv("spin_adaptive_10_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()




