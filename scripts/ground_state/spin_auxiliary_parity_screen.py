"""Check whether locally predicted parity helps distinguish ground-state spins."""
import numpy as np

from spin_adaptive import SHAPES, votes
from spin_adaptive_ensemble import select
from spin_error_coverage import read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

WEIGHTS = (.25, .5, 1.)
AUXILIARY = [(2.,5.,.35,0.,4.,"both"), (5.,3.,.35,3.,4.,"both"),
             (8.,1.,.35,0.,12.,"product")]

def parity_factors(x, group, spin, parity, fit, query, classes):
    known = fit[np.isin(parity[fit], ["+", "-"])]
    encoded = (parity[known] == "-").astype(int)
    joint = np.eye(2*classes)[2*spin[known]+encoded]
    for i, probs in enumerate(votes(x[known],group[known],joint,x[query],"EO",AUXILIARY,True)):
        if i % len(SHAPES):
            continue
        joint_probs = probs.reshape(len(query),classes,2)
        per_spin = joint_probs.sum(axis=2,keepdims=True)
        marginal = joint_probs.sum(axis=1,keepdims=True)
        conditional = (joint_probs + .02*marginal)/(per_spin+.02)
        consistency = (conditional*marginal).sum(axis=2)
        for strength in WEIGHTS:
            yield np.maximum(consistency,.001)**strength

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    lookup = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    parity = np.array([r["parity"] for r in rows])
    split = read("spin_repeat_10_splits")
    report = []
    for repeat in range(1,4):
        train = np.array([lookup[r["row_id"]] for r in split if r["repeat"]==str(repeat)
                          and r["tentative"]=="0" and r["partition"]=="train"])
        _, spin = np.unique(truth[train], return_inverse=True)
        count = spin.max()+1
        x_train,g_train,p_train = x[train],group[train],parity[train]
        own = np.flatnonzero(g_train=="EO")
        onehot = np.eye(count)[spin]
        oof = np.empty((len(PARAMS)*len(SHAPES),len(own),count))
        factors = np.empty((len(AUXILIARY)*len(WEIGHTS),len(own),count))
        order = np.random.default_rng(86100+repeat).permutation(len(own))
        for fold in np.array_split(order,5):
            valid = own[fold]
            fit = np.flatnonzero(~np.isin(np.arange(len(train)),valid))
            oof[:,fold] = list(votes(x_train[fit],g_train[fit],onehot[fit],x_train[valid],
                                    "EO",PARAMS,True))
            factors[:,fold] = list(parity_factors(x_train,g_train,spin,p_train,fit,valid,count))
        chosen, baseline, _ = select(oof,spin[own])
        guess = (oof[chosen].mean(axis=0)*factors).argmax(axis=2)
        hits = (guess==spin[own]).sum(axis=1)
        best = int(hits.argmax())
        record = dict(repeat=repeat, baseline_cv=baseline/len(own), parity_cv=hits[best]/len(own),
                      gain=(hits[best]-baseline)/len(own), option=best)
        report.append(record)
        print(record,flush=True)
    write_csv("spin_auxiliary_parity_screen.csv",report,list(report[0]))

if __name__=="__main__":
    main()
