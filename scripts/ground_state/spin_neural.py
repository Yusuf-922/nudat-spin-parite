"""Screen small neural ensembles on confirmed-only, locked spin splits."""
import argparse
import warnings
from itertools import product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_repeat_kernel import distributions
from spin_transfer import coordinates
from spin_weak_classifiers import GAPS
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

NETWORKS = list(product(("local", "shell"), ((24,), (40, 20)), (.003, .05), (False, True)))
WEIGHTS = (0., .25, .5, .75, 1.)

def inputs(x, groups):
    odd, even = x.T
    group = groups == "OE"
    base = np.column_stack((x, even-odd, group))
    edges = np.r_[0, GAPS, 184, 250]
    shell = np.searchsorted(edges, x, side="right")
    valence = (x - edges[shell-1]) / (edges[shell] - edges[shell-1])
    centers = np.arange(1, 194, 4)
    # Local basis terms let the small networks represent changes along chains.
    basis = np.exp(-.5*((x[:,:,None]-centers)/4)**2).reshape(len(x), -1)
    return {"local":np.column_stack((base, basis)),
            "shell":np.column_stack((base, basis, valence, valence.prod(axis=1)))}

def neural(data, y, fit, query, option, count):
    _, layers, alpha, _ = option
    scale = StandardScaler().fit(data[fit, :4])
    a, b = (np.column_stack((scale.transform(data[i, :4]), data[i, 4:]))
            for i in (fit, query))
    p = np.zeros((len(query), count))
    for seed in (193, 194):
        model = MLPClassifier(hidden_layer_sizes=layers, activation="tanh",
                              solver="lbfgs", alpha=alpha, max_iter=160, random_state=seed)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(a, y[fit])
        p[:,model.classes_] += model.predict_proba(b)/2
    return p

def evaluate(x, data, groups, truth, train, test, group, seed):
    labels, code = np.unique(truth[train], return_inverse=True)
    y = np.full(len(x), -1)
    y[train] = code
    onehot = np.eye(len(labels))
    own = train[groups[train] == group]
    folds = np.array_split(np.random.default_rng(seed).permutation(len(own)),4)
    network_oof = np.zeros((len(NETWORKS),len(own),len(labels)))
    kernel_oof = None
    for fold in folds:
        valid = own[fold]
        fit = train[~np.isin(train,valid)]
        same_group = fit[groups[fit] == group]
        for i, option in enumerate(NETWORKS):
            network_oof[i,fold] = neural(data[option[0]], y, fit if option[-1] else same_group,
                                         valid, option,len(labels))
        votes = np.array(list(distributions(x[fit],onehot[y[fit]],groups[fit],x[valid],group)))
        if kernel_oof is None:
            kernel_oof = np.zeros((len(votes),len(own),len(labels)))
        kernel_oof[:,fold] = votes
    actual = y[own]
    kernel_hits = (kernel_oof.argmax(axis=2)==actual).sum(axis=1)
    best_kernels = np.argsort(-kernel_hits,kind="stable")[:5]
    base = kernel_oof[best_kernels].mean(axis=0)
    base_hits = int((base.argmax(axis=1)==actual).sum())
    selection = max(((int((((1-w)*base+w*p).argmax(axis=1) == actual).sum()),i,w)
                     for i,p in enumerate(network_oof) for w in WEIGHTS),
                    key=lambda item:(item[0],-item[2]))
    hits,i,w = selection
    best_network = int((network_oof.argmax(axis=2)==actual).sum(axis=1).max())
    report = dict(kernel_cv=base_hits/len(own), strongest_single_kernel_cv=kernel_hits.max()/len(own),
                  neural_cv=best_network/len(own), combined_cv=hits/len(own),
                  gain=(hits-base_hits)/len(own), network_weight=w, network=NETWORKS[i])
    if not len(test):
        return report, None
    vote = np.zeros((len(test),len(labels)))
    if w < 1:
        chosen = set(best_kernels)
        vote += (1-w)*sum(p for j,p in enumerate(distributions(
            x[train],onehot[code],groups[train],x[test],group)) if j in chosen)/len(chosen)
    if w:
        option = NETWORKS[i]
        fit = train if option[-1] else own
        vote += w*neural(data[option[0]],y,fit,test,option,len(labels))
    return report,labels[vote.argmax(axis=1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"],r["n"]) for r in rows})
    x = coordinates(rows)
    truth = np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    data = inputs(x,groups)
    splits = read("spin_repeat_10_splits")
    results,predictions = [],[]
    for repeat in range(1,11 if test_mode else 4):
        parts = {r["row_id"]:r["partition"] for r in splits
                 if r["repeat"]==str(repeat) and r["tentative"]=="0"}
        assert set(parts) == set(index)
        train = np.array([i for key,i in index.items() if parts[key]=="train"])
        for group in GROUPS if test_mode else ("EO",):
            test = np.array([i for key,i in index.items()
                             if test_mode and parts[key]=="holdout" and groups[i]==group],dtype=int)
            report,guess = evaluate(x,data,groups,truth,train,test,group,86100+repeat)
            record = dict(repeat=repeat,category=group,**report)
            if test_mode:
                hits = int((guess==truth[test]).sum())
                record.update(correct=hits,test_rows=len(test),accuracy=hits/len(test))
                predictions.extend(dict(repeat=repeat,category=group,row_id=rows[i]["row_id"],
                                        actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,guess))
            results.append(record)
            print(record,flush=True)
    write_csv("spin_neural_10_scores.csv" if test_mode else "spin_neural_screen.csv",
              results,list(results[0]))
    if test_mode:
        write_csv("spin_neural_10_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()

