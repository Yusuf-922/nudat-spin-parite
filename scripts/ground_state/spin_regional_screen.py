"""Screen shell-specific neighborhood weights on training folds."""
import numpy as np

from spin_error_coverage import read
from spin_model import write_csv
from spin_repeat_kernel import OPTIONS, SHELLS, distributions
from spin_transfer import coordinates

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows)
    groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    split = read("spin_repeat_10_splits")
    results = []
    for repeat in range(1,4):
        train = np.array([index[r["row_id"]] for r in split if r["repeat"]==str(repeat)
                          and r["partition"]=="train" and r["tentative"]=="0"])
        _, y = np.unique(truth[train],return_inverse=True)
        onehot = np.eye(y.max()+1)[y]
        own = np.flatnonzero(groups[train]=="EO")
        regions = np.searchsorted(SHELLS,x[train[own],0],side="right")
        predicted = np.zeros((len(OPTIONS),len(own)),dtype=int)
        for fold in np.array_split(np.random.default_rng(72350+repeat).permutation(len(own)),4):
            valid = own[fold]
            keep = ~np.isin(np.arange(len(train)),valid)
            votes = distributions(x[train[keep]],onehot[keep],groups[train[keep]],x[train[valid]],"EO")
            predicted[:,fold] = np.array([p.argmax(axis=1) for p in votes])
        correct = predicted==y[own]
        # Leave each inner fold out of the region-specific setting selection.
        fold_indices = np.array_split(np.random.default_rng(72350+repeat).permutation(len(own)),4)
        hits = base = 0
        for query in fold_indices:
            select = ~np.isin(np.arange(len(own)),query)
            overall = correct[:,select].mean(axis=1)
            base += correct[overall.argmax(),query].sum()
            for region in np.unique(regions[query]):
                in_region = regions==region
                train_region = select & in_region
                model = (correct[:,train_region].sum(axis=1)+45*overall).argmax()
                hits += correct[model,query[in_region[query]]].sum()
        report = dict(repeat=repeat,regional_cv=hits/len(own),global_cv=base/len(own),
                      gain=(hits-base)/len(own))
        results.append(report)
        print(report)
    write_csv("spin_regional_screen.csv",results,list(results[0]))

if __name__=="__main__":
    main()
