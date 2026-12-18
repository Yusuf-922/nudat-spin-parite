"""Compare leave-one-out and five-fold model selection on locked spin splits."""
import argparse
import numpy as np

from spin_adaptive import votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

def evaluate(x, groups, truth, train, test, target, seed):
    labels, y = np.unique(truth[train], return_inverse=True)
    onehot = np.eye(len(labels))[y]
    a, g = x[train], groups[train]
    own = np.flatnonzero(g == target)
    loo = np.array(list(votes(a, g, onehot, a[own], target, PARAMS, True,
                              excluded_columns=own)))
    oof = np.empty_like(loo)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(own)), 5)
    for fold in folds:
        valid = own[fold]
        keep = ~np.isin(np.arange(len(train)), valid)
        oof[:, fold] = list(votes(a[keep],g[keep],onehot[keep],a[valid],target,PARAMS,True))
    chosen, hits, _ = select(loo,y[own])
    baseline, baseline_hits, _ = select(oof,y[own])
    loo_hits_on_oof = int((oof[chosen].mean(axis=0).argmax(axis=1)==y[own]).sum())
    five_hits_on_loo = int((loo[baseline].mean(axis=0).argmax(axis=1)==y[own]).sum())
    # Both selection views receive equal weight to prefer stable kernel settings.
    combined, _, _ = select(np.concatenate((loo,oof),axis=1), np.tile(y[own],2))
    stats = dict(loo_cv=hits/len(own),five_cv=baseline_hits/len(own),
                 loo_selection_five_cv=loo_hits_on_oof/len(own),
                 five_selection_loo_cv=five_hits_on_loo/len(own),
                 selected_loo=len(chosen),selected_combined=len(combined),
                 combined_five_cv=float((oof[combined].mean(axis=0).argmax(axis=1)==y[own]).mean()),
                 combined_loo_cv=float((loo[combined].mean(axis=0).argmax(axis=1)==y[own]).mean()))
    if not len(test):
        return stats, None
    active = set(combined)
    test_votes = votes(a,g,onehot,x[test],target,PARAMS,True)
    guess = labels[sum(p for i,p in enumerate(test_votes) if i in active).argmax(axis=1)]
    return stats, guess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index)==len(rows)==len({(r["z"],r["n"]) for r in rows})
    x, truth = coordinates(rows), np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    split = read("spin_repeat_10_splits")
    results, predictions = [], []
    for repeat in range(1,11 if test_mode else 4):
        partition = {r["row_id"]:r["partition"] for r in split
                     if r["repeat"]==str(repeat) and r["tentative"]=="0"}
        assert set(partition)==set(index)
        train = np.array([i for k,i in index.items() if partition[k]=="train"])
        for group in GROUPS if test_mode else ("EO",):
            test = np.array([i for k,i in index.items() if test_mode and
                             partition[k]=="holdout" and groups[i]==group],dtype=int)
            assert not np.intersect1d(train,test).size
            stats, guess = evaluate(x,groups,truth,train,test,group,86100+repeat)
            row = dict(repeat=repeat,category=group,**stats)
            if test_mode:
                correct = int((guess==truth[test]).sum())
                row.update(correct=correct,test_rows=len(test),accuracy=correct/len(test))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,guess))
            results.append(row)
            print(row,flush=True)
    write_csv("spin_loo_10_scores.csv" if test_mode else "spin_loo_screen.csv",
              results,list(results[0]))
    if test_mode:
        write_csv("spin_loo_10_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()
