"""Evaluate tentative-label support for adaptive kernel voting on matched holdouts."""
import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS
from spin_weak import candidates

CONFIDENCE = (.25, .5, 1.)

def settings_votes(x, groups, soft, weak, query, target):
    for confidence in CONFIDENCE:
        yield from votes(x, groups, soft, query, target, PARAMS, True,
                         sample_weight=np.where(weak, confidence, 1.))

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and candidates(r)]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(rows) == len(index) == len({(r["z"], r["n"]) for r in rows})
    x = coordinates(rows)
    truth = np.array([r["spin"] for r in rows])
    weak = truth == ""
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    baseline = {(r["repeat"],r["category"]):r for r in read("spin_adaptive_ensemble_scores")}
    previous = {(r["repeat"],r["row_id"]):r for r in read("spin_adaptive_ensemble_predictions")}
    records, predictions = [], []
    for repeat in range(1,11):
        parts = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)}
        assert set(parts) == set(index)
        train = np.array([i for key,i in index.items() if parts[key]=="train"])
        classes = np.array(sorted({label for i in train for label in candidates(rows[i])}))
        soft = np.array([np.isin(classes,candidates(rows[i])) for i in train],dtype=float)
        soft /= soft.sum(axis=1,keepdims=True)
        for group in GROUPS:
            own = np.flatnonzero((groups[train]==group) & ~weak[train])
            actual = np.searchsorted(classes,truth[train[own]])
            oof = np.empty((len(CONFIDENCE)*len(PARAMS)*len(SHAPES),len(own),len(classes)))
            order = np.random.default_rng(86100+repeat).permutation(len(own))
            for fold in np.array_split(order,5):
                valid = own[fold]
                fit = ~np.isin(np.arange(len(train)),valid)
                oof[:,fold] = list(settings_votes(x[train[fit]],groups[train[fit]],soft[fit],
                                                weak[train[fit]],x[train[valid]],group))
            chosen,hits,_ = select(oof,actual)
            query = np.array([i for key,i in index.items() if parts[key]=="holdout"
                              and groups[i]==group and not weak[i]])
            assert not np.intersect1d(train,query).size
            chosen_set = set(chosen)
            p = settings_votes(x[train],groups[train],soft,weak[train],x[query],group)
            guess = classes[sum(v for i,v in enumerate(p) if i in chosen_set).argmax(axis=1)]
            correct = int((guess==truth[query]).sum())
            base = baseline[str(repeat),group]
            assert int(base["test_rows"])==len(query)
            base_correct = int(base["correct"])
            records.append(dict(repeat=repeat,category=group,test_rows=len(query),
                                confirmed_correct=base_correct, supported_correct=correct,
                                confirmed_accuracy=base_correct/len(query),
                                supported_accuracy=correct/len(query),
                                tentative_training=int((weak[train] & (groups[train]==group)).sum()),
                                inner_accuracy=hits/len(own),settings=chosen.tolist()))
            for i,label in zip(query,guess):
                prior = previous[str(repeat),rows[i]["row_id"]]
                assert prior["actual_spin"]==truth[i]
                predictions.append(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],confirmed_prediction=prior["predicted_spin"],
                                        supported_prediction=label))
            print(repeat,group,base_correct,correct,len(query),flush=True)
    write_csv("spin_adaptive_supported_scores.csv",records,list(records[0]))
    write_csv("spin_adaptive_supported_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
