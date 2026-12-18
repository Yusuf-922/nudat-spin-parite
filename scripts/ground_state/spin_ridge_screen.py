"""Screen kernel ridge spin classifiers using only locked training partitions."""
from itertools import product

import numpy as np

from spin_error_coverage import read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_repeat_kernel import distributions, OPTIONS

CONFIGS = list(product((2., 5., 10.), (1., 3., 8.), (0., .25, .7), (.02, .15, .7)))

def ridge_kernels(a, b, ga, gb):
    gap = np.abs(a[:, None, :] - b)
    same = ga[:, None] == gb
    for scale, ratio, transfer, _ in CONFIGS[::3]:
        distance = ratio * gap[:,:,0] + gap[:,:,1]
        yield np.exp(-distance/scale) * np.where(same, 1., transfer)

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO", "OE") and r["spin"]]
    lookup = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows)
    y = np.array([r["spin"] for r in rows])
    g = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []
    for repeat in range(1,4):
        train = np.array([lookup[r["row_id"]] for r in splits if r["repeat"]==str(repeat)
                          and r["tentative"]=="0" and r["partition"]=="train"])
        labels, code = np.unique(y[train], return_inverse=True)
        soft = np.eye(len(labels))[code]
        own = np.flatnonzero(g[train]=="EO")
        hits = np.zeros(len(CONFIGS), dtype=int)
        base = np.zeros(len(OPTIONS), dtype=int)
        for fold in np.array_split(np.random.default_rng(72350+repeat).permutation(own),4):
            keep = ~np.isin(np.arange(len(train)),fold)
            t, v = train[keep], train[fold]
            k = ridge_kernels(x[t],x[t],g[t],g[t])
            q = ridge_kernels(x[v],x[t],g[v],g[t])
            guesses = [(b @ np.linalg.solve(a + ridge*np.eye(len(t)),soft[keep])).argmax(axis=1)
                       for a,b in zip(k,q) for ridge in (.02,.15,.7)]
            hits += (np.array(guesses)==code[fold]).sum(axis=1)
            ref = distributions(x[t],soft[keep],g[t],x[v],"EO")
            base += [(p.argmax(axis=1)==code[fold]).sum() for p in ref]
        best = int(hits.argmax())
        report.append(dict(repeat=repeat, ridge_cv=hits[best]/len(own), kernel_cv=base.max()/len(own),
                           gain=(hits[best]-base.max())/len(own), setting=CONFIGS[best]))
        print(report[-1], flush=True)
    write_csv("spin_ridge_screen.csv", report, list(report[0]))

if __name__ == "__main__":
    main()
