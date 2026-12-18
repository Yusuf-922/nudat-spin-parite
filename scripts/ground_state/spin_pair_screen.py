"""Screen a learned pairwise spin agreement model on three training partitions."""
import numpy as np

from spin_error_coverage import read
from spin_model import write_csv
from spin_repeat_kernel import SHELLS, distributions
from spin_transfer import coordinates
from spin_weak_classifiers import ExtraTreesClassifier

def pairs(x, group, a, b):
    q, t = x[a], x[b]
    delta = q - t
    shells = np.searchsorted(SHELLS, q) - np.searchsorted(SHELLS, t)
    return np.column_stack((q, t, delta, abs(delta), abs(shells), group[a] != group[b]))

def vote(model, x, group, encoded, fit, query, classes):
    a = np.repeat(query, len(fit))
    b = np.tile(fit, len(query))
    weight = model.predict_proba(pairs(x, group, a, b))[:, 1].reshape(len(query), len(fit))
    return weight**3 @ np.eye(classes)[encoded[fit]]

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    lookup = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows)
    group = np.array([r["category"] for r in rows])
    _, code = np.unique([r["spin"] for r in rows], return_inverse=True)
    splits = read("spin_repeat_10_splits")
    records = []
    for repeat in range(1,4):
        train = np.array([lookup[r["row_id"]] for r in splits if r["repeat"]==str(repeat)
                          and r["partition"]=="train" and r["tentative"]=="0"])
        own = train[group[train]=="EO"]
        baseline = None
        hits = np.zeros(2,dtype=int)
        for valid in np.array_split(np.random.default_rng(86100+repeat).permutation(own), 5):
            fit = train[~np.isin(train,valid)]
            anchor = fit[group[fit]=="EO"]
            a = np.repeat(anchor,len(fit))
            b = np.tile(fit,len(anchor))
            keep = (a!=b) & (np.abs(x[a]-x[b]).sum(axis=1)<=25)
            a,b = a[keep],b[keep]
            features = pairs(x,group,a,b)
            truth = code[a]==code[b]
            for i,leaf in enumerate((4,15)):
                model = ExtraTreesClassifier(n_estimators=32,min_samples_leaf=leaf,random_state=227)
                model.fit(features,truth)
                guess = vote(model,x,group,code,fit,valid,code.max()+1).argmax(axis=1)
                hits[i] += (guess==code[valid]).sum()
            kernel = distributions(x[fit],np.eye(code.max()+1)[code[fit]],group[fit],x[valid],"EO")
            correct = np.array([(p.argmax(axis=1)==code[valid]).sum() for p in kernel])
            baseline = correct if baseline is None else baseline+correct
        result = dict(repeat=repeat,pair_cv=hits.max()/len(own),kernel_cv=baseline.max()/len(own),
                      gain=(hits.max()-baseline.max())/len(own),leaf=(4,15)[hits.argmax()])
        records.append(result)
        print(result,flush=True)
    write_csv("spin_pair_screen.csv",records,list(records[0]))

if __name__=="__main__":
    main()
