"""Screen a neural combiner of local spin probabilities on locked splits."""
import argparse
import warnings
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_repeat_kernel import OPTIONS, SHELLS, distributions
from spin_transfer import coordinates
from spin_weak_classifiers import GAPS
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

KERNELS = ((2., 2., 0., .35), (3., 6., 0., .35), (6., 3., 4., .35),
           (2., 1., 0., 0.), (3., 8., 0., 0.), (6., 2., 4., 0.))
NETWORKS = list(product(((), (16,), (24, 12)), (.05, .5, 3.)))
BLENDS = (0., .25, .5, 1.)

def inputs(x, groups, onehot, fit, query):
    q, t = x[query], x[fit]
    delta = abs(q[:,None] - t)
    shell = abs(np.searchsorted(SHELLS,q,side="right")[:,None] -
                np.searchsorted(SHELLS,t,side="right"))
    exclude = query[:,None] == fit
    cross = groups[query,None] != groups[fit]
    channels = []
    for width, ratio, barrier, transfer in KERNELS:
        distance = delta + barrier*shell
        with np.errstate(divide="ignore"):
            logw = -(ratio*distance[:,:,0]+distance[:,:,1])/width + np.log(
                np.where(cross,transfer,1.))
        logw[exclude] = -np.inf
        weight = np.exp(logw-logw.max(axis=1,keepdims=True))
        channels.append((weight@onehot[fit])/weight.sum(axis=1,keepdims=True))
    own = np.where(exclude | cross, np.inf, delta[:,:,0]*3+delta[:,:,1])
    gap = abs(q[:,:,None]-GAPS).min(axis=2)
    features = np.column_stack((*channels, q, gap, np.log1p(own.min(axis=1))))
    return features

def network_votes(train, y, query, count, setting):
    layers, alpha = setting
    scaling = StandardScaler().fit(train)
    model = MLPClassifier(hidden_layer_sizes=layers, activation="tanh", solver="lbfgs",
                          alpha=alpha, max_iter=220, random_state=702)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning)
        model.fit(scaling.transform(train),y)
    p = np.zeros((len(query),count))
    p[:,model.classes_] = model.predict_proba(scaling.transform(query))
    return p

def evaluate(x, groups, truth, train, test, group, seed):
    labels, code = np.unique(truth[train],return_inverse=True)
    y = np.full(len(x),-1)
    y[train] = code
    count = len(labels)
    onehot = np.zeros((len(x),count))
    onehot[train,code] = 1.
    own = train[groups[train]==group]
    folds = np.array_split(np.random.default_rng(seed).permutation(len(own)),5)
    votes = np.empty((len(NETWORKS),len(own),count))
    kernel = np.empty((len(OPTIONS),len(own),count))
    for fold in folds:
        valid = own[fold]
        fit = train[~np.isin(train,valid)]
        learn = fit[groups[fit]==group]
        a = inputs(x,groups,onehot,fit,learn)
        b = inputs(x,groups,onehot,fit,valid)
        for i,setting in enumerate(NETWORKS):
            votes[i,fold] = network_votes(a,y[learn],b,count,setting)
        kernel[:,fold] = list(distributions(x[fit],onehot[fit],groups[fit],x[valid],group))
    actual = y[own]
    hits = (kernel.argmax(axis=2)==actual).sum(axis=1)
    order = np.argsort(-hits,kind="stable")[:5]
    base = kernel[order].mean(axis=0)
    reference = max(int((base.argmax(axis=1)==actual).sum()),int(hits.max()))
    options = []
    for i,p in enumerate(votes):
        for w in BLENDS:
            correct = int((((1-w)*base+w*p).argmax(axis=1)==actual).sum())
            options.append((correct,i,w))
    hits,i,w = max(options,key=lambda item:(item[0],-item[2]))
    report = dict(kernel_cv=reference/len(own),stacked_cv=hits/len(own),
                  gain=(hits-reference)/len(own),network=NETWORKS[i],network_weight=w)
    if not len(test):
        return report, None
    result = np.zeros((len(test),count))
    if w < 1:
        chosen = set(order)
        result += (1-w)*sum(p for j,p in enumerate(distributions(
            x[train],onehot[train],groups[train],x[test],group)) if j in chosen)/len(chosen)
    if w:
        a = inputs(x,groups,onehot,train,own)
        b = inputs(x,groups,onehot,train,test)
        result += w*network_votes(a,y[own],b,count,NETWORKS[i])
    return report,labels[result.argmax(axis=1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index)==len(rows)==len({(r["z"],r["n"]) for r in rows})
    x = coordinates(rows)
    truth = np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    split = read("spin_repeat_10_splits")
    records,predictions = [],[]
    for repeat in range(1,11 if test_mode else 4):
        parts = {r["row_id"]:r["partition"] for r in split
                 if r["repeat"]==str(repeat) and r["tentative"]=="0"}
        assert set(parts)==set(index)
        train = np.array([i for k,i in index.items() if parts[k]=="train"])
        for group in GROUPS if test_mode else ("EO",):
            test = np.array([i for k,i in index.items()
                             if test_mode and parts[k]=="holdout" and groups[i]==group],dtype=int)
            assert not np.intersect1d(train,test).size
            report,pred = evaluate(x,groups,truth,train,test,group,86100+repeat)
            record = dict(repeat=repeat,category=group,**report)
            if test_mode:
                hits = int((pred==truth[test]).sum())
                record.update(correct=hits,test_rows=len(test),accuracy=hits/len(test))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,pred))
            records.append(record)
            print(record,flush=True)
    write_csv("spin_stack_10_scores.csv" if test_mode else "spin_stack_screen.csv",records,list(records[0]))
    if test_mode:
        write_csv("spin_stack_10_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()

