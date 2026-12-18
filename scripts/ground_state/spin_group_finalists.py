"""Replay the best EO coordinate ensemble and evaluate the OE deformation finalist."""
import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import read
from spin_model import write_csv
from spin_physical_adaptive import SETTINGS, distances
from spin_physical_screen import measurements
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

def predict(x, groups, truth, raw, train, test, target, repeat):
    classes, y = np.unique(truth[train], return_inverse=True)
    soft = np.eye(len(classes))[y]
    own = np.flatnonzero(groups[train]==target)
    folds = np.array_split(np.random.default_rng(86100+repeat).permutation(len(own)),5)
    options = PARAMS if target=="EO" else SETTINGS
    oof = np.empty((len(options)*len(SHAPES),len(own),len(classes)))

    def outputs(fit, query):
        extra = None if target=="EO" else distances(raw,train[fit],query,(3,),6.)
        return votes(x[train[fit]],groups[train[fit]],soft[fit],x[query],target,
                     options,True,extra_distance=extra)

    for fold in folds:
        valid = own[fold]
        fit = ~np.isin(np.arange(len(train)),valid)
        oof[:,fold] = list(outputs(fit,train[valid]))
    if target=="EO":
        chosen, _, _ = select(oof,y[own])
    else:
        correct = (oof.argmax(axis=2)==y[own]).sum(axis=1)
        chosen = [int(correct.argmax())]
    active = set(chosen)
    result = outputs(np.ones(len(train),dtype=bool),test)
    return classes[sum(p for i,p in enumerate(result) if i in active).argmax(axis=1)]

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index)==len(rows)==len({(r["z"],r["n"]) for r in rows})
    x,raw = coordinates(rows), measurements(rows)
    groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    baseline = {(r["repeat"],r["category"],r["row_id"]):r for r in read("spin_adaptive_ensemble_predictions")}
    oe_pilot = {(r["repeat"],r["row_id"]):r for r in read("spin_physical_adaptive_predictions")
                if r["category"]=="OE" and r["extra_id"]=="11"}
    records,predictions = [],[]
    for repeat in range(1,11):
        parts = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                 and r["tentative"]=="0"}
        assert set(parts)==set(index)
        train = np.array([i for rid,i in index.items() if parts[rid]=="train"])
        for target in ("EO","OE"):
            test = np.array([i for rid,i in index.items() if parts[rid]=="holdout" and groups[i]==target])
            assert not np.intersect1d(train,test).size
            assert len(test)==(101 if target=="EO" else 96)
            guesses = predict(x,groups,truth,raw,train,test,target,repeat)
            for i,p in zip(test,guesses):
                rid = rows[i]["row_id"]
                old = baseline[str(repeat),target,rid]
                assert old["actual_spin"]==truth[i]
                if target=="EO":
                    assert old["predicted_spin"]==p
                if target=="OE" and repeat<=2:
                    assert oe_pilot[str(repeat),rid]["predicted_spin"]==p
                predictions.append(dict(repeat=repeat,category=target,row_id=rid,
                                        actual_spin=truth[i],predicted_spin=p))
            hits = int((guesses==truth[test]).sum())
            record = dict(repeat=repeat,category=target,correct=hits,test_rows=len(test),
                          accuracy=hits/len(test),model="adaptive ensemble" if target=="EO" else
                          "adaptive distance with even-even neighbor deformation")
            records.append(record)
            print(record,flush=True)
    write_csv("spin_group_finalists_10_scores.csv",records,list(records[0]))
    write_csv("spin_group_finalists_10_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
