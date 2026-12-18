"""Gradient boosting screen for confirmed-spin physical measurement subsets."""
from itertools import combinations, product
import numpy as np
from spin_physical_screen import (FIELDS, GROUPS, ROUNDS, measurements, read,
                                  build_inputs, coordinates)
from spin_model import write_csv
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier

SUBSETS = [s for n in range(5) for s in combinations(range(4), n)]
BOOST = [(depth, leaf, rate, l2) for depth, leaf, rate, l2 in product(
    (2, 3), (8,), (.08,), (1., 10.))]
CONTROL = [("extra", leaf) for leaf in (1, 2, 4)]

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    idx = {r["row_id"]: i for i, r in enumerate(rows)}
    x = coordinates(rows); groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows]); raw = measurements(rows)
    geom = build_inputs(x, groups)
    splits = read("spin_repeat_10_splits")
    base = {(r["repeat"],r["category"]):r for r in read("spin_adaptive_ensemble_scores")}
    configs = [("boost", s, p) for s in SUBSETS for p in BOOST] + [(k,(),p) for k,p in CONTROL]
    output=[]
    for repeat in ROUNDS:
        parts={r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat) and r["tentative"]=="0"}
        train=np.array([i for rid,i in idx.items() if parts[rid]=="train"])
        for group in GROUPS:
            own=train[groups[train]==group]
            order=np.random.default_rng(86100+repeat).permutation(own)
            hits=np.zeros(len(configs),int)
            for valid in np.array_split(order,5):
                fit=train[~np.isin(train,valid)]
                classes=np.unique(truth[fit]); y=np.searchsorted(classes,truth)
                for j,(family,subset,param) in enumerate(configs):
                    phys=raw[:,subset] if subset else raw[:,:0]
                    med=np.nanmedian(phys[fit],axis=0) if subset else np.array([])
                    med=np.where(np.isfinite(med),med,0.)
                    data=np.column_stack((geom,np.where(np.isfinite(phys),phys,med)))
                    if family=="boost":
                        depth,leaf,rate,l2=param
                        model=HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=2**depth,
                            min_samples_leaf=leaf,learning_rate=rate,l2_regularization=l2,
                            random_state=435,early_stopping=False)
                    else:
                        model=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=param,
                            max_features=1.,random_state=435,n_jobs=1)
                    model.fit(data[fit],y[fit]); pred=classes[model.predict(data[valid])]
                    hits[j]+=(pred==truth[valid]).sum()
            b=float(base[str(repeat),group]["ensemble_cv"])
            for (family,subset,param),correct in zip(configs,hits):
                acc=correct/len(own)
                output.append(dict(repeat=repeat,category=group,family=family,
                    features="+".join(FIELDS[i] for i in subset) or "none",
                    setting=str(param),correct=int(correct),rows=len(own),cv_accuracy=acc,
                    baseline_ensemble_cv=b,gain=acc-b))
            print(repeat,group,"completed",flush=True)
    write_csv("spin_physical_boost_screen.csv",output,list(output[0]))

if __name__=="__main__": main()

