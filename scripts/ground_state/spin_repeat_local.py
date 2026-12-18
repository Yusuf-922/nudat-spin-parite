"""Learn where chain interpolation is supported by confirmed training spins."""
import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates

def distributions(x, y, q):
    delta = q[:, None, :] - x
    abs_delta = abs(delta)
    odd, even = abs_delta.transpose(2,0,1)
    # Parallel chains, nearby valence configurations and isotone/isotope trends.
    distances = [
        6*odd + even, 3*odd + even, odd + even, odd + 3*even,
        4*odd + abs(delta.sum(axis=2)), 4*odd + abs(delta[:,:,0]-delta[:,:,1]),
        2*odd + abs(delta[:,:,1]-1.5*delta[:,:,0]),
    ]
    for distance in distances:
        indices = np.argsort(distance, axis=1, kind="stable")[:, :12]
        local = np.take_along_axis(distance, indices, axis=1)
        for scale in (1., 3., 8.):
            for k in (3, 7, 12):
                w = np.exp(-(local[:,:k]-local[:,:1])/scale)
                p = (w[:,:,None]*y[indices[:,:k]]).sum(axis=1)
                yield p / w.sum(axis=1, keepdims=True)
    same = odd == 0
    left = np.where(same & (delta[:,:,1]>0), even, np.inf)
    right = np.where(same & (delta[:,:,1]<0), even, np.inf)
    li, ri = left.argmin(axis=1), right.argmin(axis=1)
    a, b = left.min(axis=1), right.min(axis=1)
    base = np.eye(y.shape[1])[y[(6*odd+even).argmin(axis=1)].argmax(axis=1)]
    for scale in (3., 8., 16.):
        wa, wb = np.exp(-a/scale), np.exp(-b/scale)
        for prior in (.1, .5, 1.):
            p = wa[:,None]*y[li] + wb[:,None]*y[ri] + prior*base
            yield p/p.sum(axis=1, keepdims=True)

def fit_predict(x, truth, train, test, seed):
    classes, encoded = np.unique(truth[train], return_inverse=True)
    y = np.eye(len(classes))[encoded]
    folds = []
    for offset in range(3):
        order = np.random.default_rng(seed+offset).permutation(len(train))
        for valid in np.array_split(order,5):
            fit = ~np.isin(np.arange(len(train)), valid)
            votes = np.array(list(distributions(x[train[fit]],y[fit],x[train[valid]])))
            folds.append((votes,encoded[valid]))
    hits = sum((p.argmax(axis=2)==a).sum(axis=1) for p,a in folds)
    loss = sum(-np.log(np.maximum(p[:,np.arange(len(a)),a],1e-9)).sum(axis=1)
               for p,a in folds)
    order = np.lexsort((loss,-hits))
    def ensemble(n):
        return sum((p[order[:n]].mean(axis=0).argmax(axis=1)==a).sum() for p,a in folds)
    best = max((1,3,7,15,30),key=ensemble)
    p = np.array(list(distributions(x[train],y,x[test])))
    return classes[p[order[:best]].sum(axis=0).argmax(axis=1)],order[:best].tolist()

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x,truth = coordinates(rows),np.array([r["spin"] for r in rows])
    split = read("spin_repeat_10_splits")
    results,predictions = [],[]
    for repeat in range(1,11):
        for group in GROUPS:
            by_partition = {p:np.array([index[r["row_id"]] for r in split
                                       if r["repeat"]==str(repeat) and r["category"]==group
                                       and r["tentative"]=="0" and r["partition"]==p])
                            for p in ("train","holdout")}
            train,test = by_partition.values()
            assert not np.intersect1d(train,test).size
            guess,selected = fit_predict(x,truth,train,test,84200+repeat)
            correct = int((guess==truth[test]).sum())
            results.append(dict(repeat=repeat,category=group,test_rows=len(test),correct=correct,
                                accuracy=correct/len(test),selected=selected))
            predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                    actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,guess))
    write_csv("spin_repeat_local_scores.csv",results,list(results[0]))
    write_csv("spin_repeat_local_predictions.csv",predictions,list(predictions[0]))
    for group in GROUPS:
        print(group,np.mean([r["accuracy"] for r in results if r["category"]==group]))

if __name__ == "__main__":
    main()
