"""Screen soft voting across top shell-aware settings using locked train splits."""
import argparse

import numpy as np

from spin_adaptive import SHAPES, votes
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

SIZES = (1, 5, 15, 40, 80)

def select(oof, truth):
    correct = (oof.argmax(axis=2) == truth).sum(axis=1)
    loss = -np.log(np.maximum(oof[:,np.arange(len(truth)),truth],1e-8)).sum(axis=1)
    ranked = np.lexsort((np.arange(len(correct)),loss,-correct))
    hits = [(oof[ranked[:size]].mean(axis=0).argmax(axis=1)==truth).sum() for size in SIZES]
    best = int(np.argmax(hits))
    return ranked[:SIZES[best]],int(hits[best]),int(correct.max())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index)==len(rows)==len({(r["z"],r["n"]) for r in rows})
    x, truth = coordinates(rows), np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report, predictions = [], []
    for repeat in range(1,11 if test_mode else 4):
        parts = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                 and r["tentative"]=="0"}
        assert set(parts)==set(index)
        train = np.array([i for key,i in index.items() if parts[key]=="train"])
        labels,y = np.unique(truth[train],return_inverse=True)
        onehot = np.eye(len(labels))[y]
        for group in GROUPS if test_mode else ("EO",):
            own = np.flatnonzero(groups[train]==group)
            fold_order = np.random.default_rng(86100+repeat).permutation(len(own))
            oof = np.empty((len(PARAMS)*len(SHAPES),len(own),len(labels)))
            for fold in np.array_split(fold_order,5):
                valid = own[fold]
                fit = ~np.isin(np.arange(len(train)),valid)
                oof[:,fold] = list(votes(x[train[fit]],groups[train[fit]],onehot[fit],
                                         x[train[valid]],group,PARAMS,True))
            chosen,hits,baseline = select(oof,y[own])
            record = dict(repeat=repeat,category=group,models=len(chosen),
                          ensemble_cv=hits/len(own),single_cv=baseline/len(own),
                          gain=(hits-baseline)/len(own))
            if test_mode:
                test = np.array([i for key,i in index.items() if parts[key]=="holdout"
                                 and groups[i]==group])
                assert not np.intersect1d(train,test).size
                active = set(chosen)
                outcome = votes(x[train],groups[train],onehot,x[test],group,PARAMS,True)
                guess = labels[sum(p for i,p in enumerate(outcome) if i in active).argmax(axis=1)]
                correct = int((guess==truth[test]).sum())
                record.update(correct=correct,test_rows=len(test),accuracy=correct/len(test))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,guess))
            report.append(record)
            print(record,flush=True)
    write_csv("spin_adaptive_ensemble_scores.csv" if test_mode else "spin_adaptive_ensemble_screen.csv",
              report,list(report[0]))
    if test_mode:
        write_csv("spin_adaptive_ensemble_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()
