"""Screen local linear corrections to shell-aware spin voting."""
import argparse
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_repeat_kernel import SHELLS, distributions
from spin_transfer import coordinates

SETTINGS = list(product((2., 4., 8.), (1., 3., 7.), (0., 5.), (0., .35),
                        (.015, .12, .8), (.5, 1.)))

def local_votes(x, groups, y, query, target):
    delta = (x - query[:, None]) / 2
    shell = np.searchsorted(SHELLS, x, side="right")
    q_shell = np.searchsorted(SHELLS, query, side="right")
    crossing = abs(shell - q_shell[:, None])
    same_group = groups == target
    for width, ratio, barrier, transfer in product((2.,4.,8.),(1.,3.,7.),(0.,5.),(0.,.35)):
        distance = ratio*(abs(delta[:,:,0])+barrier*crossing[:,:,0])
        distance += abs(delta[:,:,1])+barrier*crossing[:,:,1]
        with np.errstate(divide="ignore"):
            log_weight = -distance/width + np.log(np.where(same_group,1.,transfer))
        weight = np.exp(log_weight-log_weight.max(axis=1,keepdims=True))
        weight /= weight.sum(axis=1,keepdims=True)
        design = np.concatenate((np.ones((*delta.shape[:2],1)),delta,
                                 np.broadcast_to(~same_group,delta.shape[:2])[:,:,None]),axis=2)
        weighted = design.transpose(0,2,1)*weight[:,None,:]
        matrix = weighted @ design
        target_sum = weighted @ y
        base = target_sum[:,0]
        for regularization in (.015,.12,.8):
            penalty = np.diag([0.,regularization,regularization,regularization])
            linear = np.linalg.solve(matrix+penalty,target_sum)[:,0]
            for blend in (.5,1.):
                yield ((1-blend)*base+blend*linear).argmax(axis=1)

def evaluate(x, y, group, train, test, target, seed):
    labels, encoded = np.unique(y[train],return_inverse=True)
    onehot = np.eye(len(labels))[encoded]
    own = np.flatnonzero(group[train]==target)
    hits = np.zeros(len(SETTINGS),dtype=int)
    base_hits = None
    for fold in np.array_split(np.random.default_rng(seed).permutation(own),5):
        keep = ~np.isin(np.arange(len(train)),fold)
        fit, valid = train[keep], train[fold]
        candidates = local_votes(x[fit],group[fit],onehot[keep],x[valid],target)
        hits += [(p==encoded[fold]).sum() for p in candidates]
        base = distributions(x[fit],onehot[keep],group[fit],x[valid],target)
        correct = np.array([(p.argmax(axis=1)==encoded[fold]).sum() for p in base])
        base_hits = correct if base_hits is None else base_hits+correct
    best = int(hits.argmax())
    stats = dict(local_linear_cv=hits[best]/len(own), kernel_cv=base_hits.max()/len(own),
                 gain=(hits[best]-base_hits.max())/len(own), setting=SETTINGS[best])
    if not len(test):
        return stats, None
    guesses = local_votes(x[train],group[train],onehot,x[test],target)
    return stats, labels[next(p for i,p in enumerate(guesses) if i==best)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x, y = coordinates(rows), np.array([r["spin"] for r in rows])
    group = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report, predictions = [], []
    for repeat in range(1,11 if test_mode else 4):
        partition = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                     and r["tentative"]=="0"}
        assert set(partition)==set(index)
        train = np.array([i for k,i in index.items() if partition[k]=="train"])
        for target in GROUPS if test_mode else ("EO",):
            test = np.array([i for k,i in index.items() if test_mode and
                             partition[k]=="holdout" and group[i]==target],dtype=int)
            assert not np.intersect1d(train,test).size
            stats, guess = evaluate(x,y,group,train,test,target,86100+repeat)
            result = dict(repeat=repeat,category=target,**stats)
            if test_mode:
                correct = int((guess==y[test]).sum())
                result.update(correct=correct,test_rows=len(test),accuracy=correct/len(test))
                predictions.extend(dict(repeat=repeat,category=target,row_id=rows[i]["row_id"],
                                        actual_spin=y[i],predicted_spin=p) for i,p in zip(test,guess))
            report.append(result)
            print(result,flush=True)
    write_csv("spin_local_linear_10_scores.csv" if test_mode else "spin_local_linear_screen.csv",
              report,list(report[0]))
    if test_mode:
        write_csv("spin_local_linear_10_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
