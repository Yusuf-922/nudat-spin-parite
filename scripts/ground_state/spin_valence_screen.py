"""Screen valence coordinates as additions to the spin kernel."""
import argparse
from itertools import product

import numpy as np

from spin_error_coverage import read
from spin_model import write_csv
from spin_repeat_kernel import SHELLS, distributions
from spin_transfer import coordinates

PARAMS = list(product((2., 5., 10.), (2., 5., 12.), (0., .35),
                      (0., 3.), (1., 4., 12.), ("fill", "product", "both")))

def structure(x, boundaries=SHELLS):
    edges = np.searchsorted(boundaries,x,side="right")
    low, high = boundaries[edges-1], boundaries[edges]
    filled = (x-low)/(high-low)
    valence = np.minimum(x-low, high-x)
    return edges, filled, np.sqrt(valence.prod(axis=1)), valence

def votes(x, y, groups, query, target, asymmetry=0., mass_shift=0., params=PARAMS, mirror_width=0., boundaries=SHELLS):
    gap = abs(query[:,None]-x)
    a, fill, valence, particles = structure(x, boundaries)
    b, qfill, qvalence, qparticles = structure(query, boundaries)
    crosses = abs(b[:,None]-a)
    # Coordinates are odd/even, so the sign of N-Z flips for odd protons.
    imbalance = (x[:,0]-x[:,1])*np.where(groups=="EO",1,-1)
    qimbalance = (query[:,0]-query[:,1])*(1 if target=="EO" else -1)
    imbalance_distance = abs(qimbalance[:,None]-imbalance)
    mass_distance = abs(query.sum(axis=1)[:, None] - x.sum(axis=1))
    mirror_penalty = np.zeros_like(imbalance_distance, dtype=float)
    if mirror_width:
        # The odd/even axes align mirror pairs. Limit borrowing as asymmetry grows.
        mirror_penalty = ((abs(qimbalance[:, None]) + abs(imbalance)) /
                          mirror_width) * (groups != target)
    filling_distance = abs(qfill[:, None] - fill)
    df = filling_distance.sum(axis=2)
    dv = abs(qvalence[:,None]-valence)
    dp = abs(qparticles[:, None] - particles).sum(axis=2)
    descriptors = {"fill":df, "product":dv/4, "both":df+dv/4,
                   "particles":dp/4, "deformation":df+(dp+dv)/4,
                   "odd_fill":2*filling_distance[:,:,0]+.5*filling_distance[:,:,1],
                   "even_fill":.5*filling_distance[:,:,0]+2*filling_distance[:,:,1],
                   "odd_fill_product":2*filling_distance[:,:,0]+.5*filling_distance[:,:,1]+dv/4,
                   "even_fill_product":.5*filling_distance[:,:,0]+2*filling_distance[:,:,1]+dv/4}
    for width, ratio, transfer, barrier, strength, mode in params:
        distance = ratio*gap[:,:,0]+gap[:,:,1]
        distance += barrier*(ratio*crosses[:,:,0]+crosses[:,:,1])
        distance += strength*descriptors[mode] + asymmetry*imbalance_distance + mass_shift*mass_distance
        with np.errstate(divide="ignore"):
            log_weight = -distance/width+np.log(np.where(groups==target,1.,transfer)) - mirror_penalty
        weight = np.exp(log_weight-log_weight.max(axis=1,keepdims=True))
        yield (weight@y).argmax(axis=1)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--asymmetry", action="store_true")
    parser.add_argument("--mass", action="store_true")
    parser.add_argument("--particles", action="store_true")
    parser.add_argument("--weighted-filling", action="store_true")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--subshell", action="store_true")
    args = parser.parse_args()
    test_mode = args.test
    strengths = (0., .25, .75, 1.5, 3.) if args.asymmetry else (0.,)
    masses = (0., .25, .75, 1.5, 3.) if args.mass else (0.,)
    mirror_widths = (0., 8., 20., 45.) if args.mirror else (0.,)
    shell_grids = [SHELLS]
    if args.subshell:
        shell_grids += [
            np.sort(np.r_[SHELLS, 14, 40, 64, 92]),
            np.sort(np.r_[SHELLS, 6, 14, 32, 40, 56, 64, 92, 100]),
        ]
    additions = list(product(shell_grids, strengths, masses, mirror_widths))
    params = PARAMS + [(*item[:-1], mode) for item in PARAMS[::3]
                       for mode in ("particles", "deformation")] if args.particles else PARAMS
    if args.weighted_filling:
        params = params + [(*item[:-1], mode) for item in PARAMS[::3]
                           for mode in ("odd_fill", "even_fill", "odd_fill_product", "even_fill_product")]
    prefix = ("spin_subshell" if args.subshell else "spin_mirror" if args.mirror else "spin_weighted_filling" if args.weighted_filling else "spin_particles" if args.particles else "spin_mass" if args.mass else
              "spin_asymmetry" if args.asymmetry else "spin_valence")
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    lookup = {r["row_id"]:i for i,r in enumerate(rows)}
    x = coordinates(rows)
    y = np.array([r["spin"] for r in rows])
    groups = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report, predictions = [], []
    for repeat in range(1,11 if test_mode else 4):
        train = np.array([lookup[r["row_id"]] for r in splits if r["repeat"]==str(repeat)
                          and r["tentative"]=="0" and r["partition"]=="train"])
        _, code = np.unique(y[train],return_inverse=True)
        soft = np.eye(code.max()+1)[code]
        classes = np.unique(y[train])
        for group in ("EO", "OE") if test_mode else ("EO",):
            own = np.flatnonzero(groups[train] == group)
            hits = np.zeros(len(params)*len(additions), dtype=int)
            base = None
            order = np.random.default_rng(86100 + repeat).permutation(own)
            for fold in np.array_split(order, 5):
                keep = ~np.isin(np.arange(len(train)), fold)
                fit, valid = train[keep], train[fold]
                scores = (guess for grid, strength, mass, mirror in additions for guess in
                          votes(x[fit], soft[keep], groups[fit], x[valid], group, strength, mass, params, mirror, grid))
                hits += [(p == code[fold]).sum() for p in scores]
                ref = distributions(x[fit], soft[keep], groups[fit], x[valid], group)
                got = np.array([(p.argmax(axis=1) == code[fold]).sum() for p in ref])
                base = got if base is None else base + got
            best = int(hits.argmax())
            strength_index, option = divmod(best, len(params))
            grid, strength, mass, mirror = additions[strength_index]
            record = dict(repeat=repeat, category=group, valence_cv=hits[best]/len(own),
                          kernel_cv=base.max()/len(own), gain=(hits[best]-base.max())/len(own),
                          setting=params[option], asymmetry=strength, mass_shift=mass, mirror_width=mirror, shell_grid=grid.tolist(), prior_valence_cv=hits[:len(PARAMS)].max()/len(own))
            if test_mode:
                test = np.array([lookup[r["row_id"]] for r in splits if r["repeat"]==str(repeat)
                                 and r["tentative"]=="0" and r["partition"]=="holdout"
                                 and r["category"]==group])
                assert not np.intersect1d(train, test).size
                output = votes(x[train], soft, groups[train], x[test], group, strength, mass, params, mirror, grid)
                guess = classes[next(p for i,p in enumerate(output) if i == option)]
                correct = int((guess == y[test]).sum())
                record.update(correct=correct, test_rows=len(test), accuracy=correct/len(test))
                predictions.extend(dict(repeat=repeat, category=group, row_id=rows[i]["row_id"],
                                        actual_spin=y[i], predicted_spin=p) for i,p in zip(test, guess))
            report.append(record)
            print(record, flush=True)
    write_csv(f"{prefix}_10_scores.csv" if test_mode else f"{prefix}_screen.csv",
              report, list(report[0]))
    if test_mode:
        write_csv(f"{prefix}_10_predictions.csv", predictions, list(predictions[0]))

if __name__=="__main__":
    main()







