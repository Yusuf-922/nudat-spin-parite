"""Screen anisotropic SVMs against matched kernel votes on training folds."""
from itertools import product

import numpy as np

from spin_error_coverage import read
from spin_model import write_csv
from spin_repeat_kernel import OPTIONS, distributions
from spin_transfer import coordinates
from spin_weak_classifiers import SVC

SETTINGS = list(product((1., 2.5, 6., 15.), (2., 5., 12.), (.3, 3., 20.), (0., .35, 1.)))

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO", "OE") and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows).astype(float)
    y = np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []
    for repeat in range(1,4):
        train = np.array([index[r["row_id"]] for r in splits
                          if r["repeat"]==str(repeat) and r["partition"]=="train"
                          and r["tentative"]=="0"])
        _, code = np.unique(y[train],return_inverse=True)
        soft = np.eye(code.max()+1)[code]
        own = np.flatnonzero(groups[train]=="EO")
        hits = np.zeros(len(SETTINGS),dtype=int)
        baseline = np.zeros(len(OPTIONS),dtype=int)
        for fold in np.array_split(np.random.default_rng(72350+repeat).permutation(own),4):
            keep = ~np.isin(np.arange(len(train)),fold)
            fit, valid = train[keep], train[fold]
            other = groups[fit]!="EO"
            for i,(ratio,width,c,transfer) in enumerate(SETTINGS):
                use = ~other if transfer==0 else np.ones(len(fit),dtype=bool)
                scaled = x * [ratio/width,1/width]
                augmented = np.column_stack((scaled,(groups=="OE")*.5))
                weights = np.where(other,transfer,1.)
                model = SVC(C=c,gamma=.5)
                model.fit(augmented[fit[use]],code[keep][use],sample_weight=weights[use])
                hits[i] += (model.predict(augmented[valid])==code[fold]).sum()
            baseline += [(p.argmax(axis=1)==code[fold]).sum() for p in distributions(
                x[fit],soft[keep],groups[fit],x[valid],"EO")]
        best = int(hits.argmax())
        report.append(dict(repeat=repeat,svm_cv=hits[best]/len(own),
                           kernel_cv=baseline.max()/len(own),
                           gain=(hits[best]-baseline.max())/len(own),setting=SETTINGS[best]))
        print(report[-1],flush=True)
    write_csv("spin_svm_screen.csv",report,list(report[0]))

if __name__=="__main__":
    main()
