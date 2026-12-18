"""Screen density-corrected shell kernels on the existing confirmed-only folds."""
from itertools import product
import numpy as np

from spin_error_coverage import read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS, structure

SHAPES = ((1., 0), (2., 0), (1., 4), (1., 8))
CORRECTIONS = (0., .25, .5, 1.)

def distance(query, fit, ratio, barrier, strength, mode):
    a, fill, valence, _ = structure(query)
    b, train_fill, train_valence, _ = structure(fit)
    d = (abs(query[:,None]-fit) + barrier*abs(a[:,None]-b)) @ [ratio, 1.]
    fill_distance = abs(fill[:,None]-train_fill).sum(axis=2)
    product_distance = abs(valence[:,None]-train_valence)/4
    return d + strength*dict(fill=fill_distance, product=product_distance,
                             both=fill_distance+product_distance)[mode]

def predictions(x, g, labels, fit, query, target, settings):
    same = g[fit] == target
    for width, ratio, transfer, barrier, strength, mode in settings:
        d = distance(x[query],x[fit],ratio,barrier,strength,mode)
        within = distance(x[fit],x[fit],ratio,barrier,strength,mode)
        group_match = g[fit,None] == g[fit]
        density = (np.exp(-within/width)*group_match).sum(axis=1)
        with np.errstate(divide="ignore"):
            prior = np.log(np.where(same,1.,transfer))
        for exponent, neighbors in SHAPES:
            scale = width
            if neighbors:
                eligible = np.where(np.isfinite(prior),d,np.inf)
                nearest = np.partition(eligible,neighbors-1,axis=1)[:,neighbors-1]
                scale = np.sqrt(width*np.maximum(nearest/2,1))[:,None]
            log_weight = -(d/scale)**exponent + prior
            for correction in CORRECTIONS:
                logw = log_weight-correction*np.log(density)
                w = np.exp(logw-logw.max(axis=1,keepdims=True))
                yield (w@labels).argmax(axis=1)

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows)
    g = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    split = read("spin_repeat_10_splits")
    settings = [p for p in PARAMS if p[0] in (2.,5.) and p[1] in (5.,12.)]
    records = []
    for repeat in range(1,4):
        train = np.array([index[r["row_id"]] for r in split if r["repeat"]==str(repeat)
                          and r["tentative"]=="0" and r["partition"]=="train"])
        classes, y = np.unique(truth[train],return_inverse=True)
        own = np.flatnonzero(g[train]=="EO")
        votes = np.eye(len(classes))[y]
        hits = np.zeros((len(settings),len(SHAPES),len(CORRECTIONS)),dtype=int)
        order = np.random.default_rng(86100+repeat).permutation(own)
        for validation in np.array_split(order,5):
            fit = ~np.isin(np.arange(len(train)),validation)
            output = predictions(x,g,votes[fit],train[fit],train[validation],"EO",settings)
            hits += np.array([(p==y[validation]).sum() for p in output]).reshape(hits.shape)
        i,j,k = np.unravel_index(hits.argmax(),hits.shape)
        base = int(hits[:,:,0].max())
        record = dict(repeat=repeat,cv_accuracy=hits[i,j,k]/len(own),baseline_cv=base/len(own),
                      gain=(hits[i,j,k]-base)/len(own),setting=settings[i],shape=SHAPES[j],
                      density_correction=CORRECTIONS[k])
        records.append(record)
        print(record,flush=True)
    write_csv("spin_density_screen.csv",records,list(records[0]))

if __name__=="__main__":
    main()
