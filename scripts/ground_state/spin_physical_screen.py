"""Screen measured-input variants, then evaluate shortlisted models on two holdouts."""
import argparse
import csv
from itertools import combinations, product
import re
from pathlib import Path

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_transfer import coordinates
from spin_valence_screen import structure
from spin_weak_classifiers import ExtraTreesClassifier, SVC
from sklearn.ensemble import RandomForestClassifier

FIELDS = ("separation", "pairing", "excitation", "deformation")
SUBSETS = [subset for n in range(5) for subset in combinations(range(4), n)]
SETTINGS = (
    ("kernel", 2., 5., 4., .35), ("kernel", 2., 5., 12., .35),
    ("kernel", 2., 8., 8., .35), ("kernel", 4., 5., 8., .35),
    ("kernel", 2., 3., 4., 0.), ("kernel", 2., 5., 12., 0.),
    ("kernel", 5., 12., 8., .35), ("kernel", 3., 5., 2., .35),
    ("extra", 1, 0.), ("extra", 2, .35),
    ("forest", 1, 0.), ("forest", 2, .35),
    ("svm", 5., .25), ("svm", 20., .5),
)
ROUNDS = (1, 2)

def key(row):
    return int(row["z"]), int(row["n"])

def numeric(row, field):
    try:
        number = float(row.get(field, ""))
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan

def measurements(rows):
    source = Path.home() / "Downloads/nudat/demo/nudat_master_complete.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        full = {key(r):r for r in csv.DictReader(stream) if r["level_order"] in ("1", "1.0")}
    ground = {key(r):r for r in read("master_ground_state")}
    data = []
    for row in rows:
        z,n = key(row)
        g = ground[z,n]
        detail = full[z,n]
        neutron = row["category"] == "EO"
        kind = "neutron" if neutron else "proton"
        separation = kind + "SeparationEnergy"
        s = numeric(g, separation+"_keV")
        if re.search(r"\b(?:AP|SY|CA|Syst)\b|[#?]", detail[separation+".formats.NDS"]):
            s = np.nan
        p = numeric(g, "pairingGap_keV")
        if g["pairingGap_isSystematics"].lower()=="true" or re.search(
            r"\b(?:AP|SY|CA|Syst)\b|[#?]", detail["pairingGap.formats.NDS"]):
            p = np.nan
        e = numeric(g, "firstExcitedStateEnergy_keV")
        if not np.isfinite(numeric(g, "firstExcitedStateEnergy_uncertainty_keV")) or e <= 0:
            e = np.nan
        neighbor = ground.get((z,n-1) if neutron else (z-1,n), {})
        d = numeric(neighbor, "quadrupoleDeformation")
        if not np.isfinite(numeric(neighbor, "quadrupoleDeformation_uncertainty")):
            d = np.nan
        data.append((s,p,np.log1p(e),d))
    return np.array(data)

def scales(raw, fit):
    columns = raw[fit].T
    median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                       for c in columns])
    iqr = np.array([np.diff(np.percentile(c[np.isfinite(c)], [25,75]))[0]
                    if np.isfinite(c).any() else 1. for c in columns])
    return np.clip((raw-median)/np.where(iqr>0,iqr,1.),-8,8)

def build_inputs(x, groups):
    _,fill,product_value,particles = structure(x)
    return np.column_stack((x,fill,product_value,particles,x[:,0]-x[:,1],groups=="OE"))

def predict(x, geometry, g, y, raw, train, query, target, subset, setting, count):
    kind,*params = setting
    features = scales(raw[:,subset],train) if subset else raw[:,:0]
    if kind == "kernel":
        width, ratio, strength, transfer = params
        delta = abs(x[query,None]-x[train])
        distance = delta @ [ratio,1.]
        distance += 8*abs(geometry[query,None,2:4]-geometry[train,2:4]).sum(axis=2)
        if subset:
            physical = abs(features[query,None]-features[train])
            distance += strength*np.nan_to_num(physical,nan=0.).sum(axis=2)/len(subset)
        with np.errstate(divide="ignore"):
            logw = -distance/width+np.log(np.where(g[train]==target,1.,transfer))
        weight = np.exp(logw-logw.max(axis=1,keepdims=True))
        return (weight@np.eye(count)[y[train]]).argmax(axis=1)
    data = np.column_stack((geometry,np.nan_to_num(features,nan=0.)))
    if kind == "svm":
        fit = train[g[train]==target]
        standard = data[fit].std(axis=0)
        data = (data-data[fit].mean(axis=0))/np.where(standard>0,standard,1.)
        model = SVC(C=params[0],gamma=params[1])
        return model.fit(data[fit],y[fit]).predict(data[query])
    leaf,transfer = params
    fit = train if transfer else train[g[train]==target]
    model_type = ExtraTreesClassifier if kind=="extra" else RandomForestClassifier
    model = model_type(n_estimators=32,min_samples_leaf=leaf,random_state=435,max_features=1.)
    model.fit(data[fit],y[fit],sample_weight=np.where(g[fit]==target,1.,transfer))
    return model.predict(data[query])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",action="store_true")
    pilot = parser.parse_args().pilot
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index)==len(rows)==len({key(r) for r in rows})
    x = coordinates(rows)
    groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    raw = measurements(rows)
    geometry = build_inputs(x,groups)
    splits = read("spin_repeat_10_splits")
    baseline = {(r["repeat"],r["category"]):r for r in read("spin_adaptive_ensemble_scores")}
    candidates = [(s,c) for s,c in product(SUBSETS,SETTINGS) if s or c[0]!="kernel"]
    lookup = {str((s,c)):(s,c) for s,c in candidates}
    reports, outcomes = [], []
    if pilot:
        screens = read("spin_physical_screen")
        shortlisted = {}
        for group in GROUPS:
            rank = []
            for config in lookup:
                results = [r for r in screens if r["category"]==group and r["configuration"]==config]
                if len(results)!=len(ROUNDS):
                    continue
                gains = [float(r["gain"]) for r in results]
                if min(gains)>=-.025 and sum(gains)/len(gains)>=-.01:
                    rank.append((float(np.mean(gains)),config))
            chosen,seen = [],set()
            for _, config in sorted(rank,reverse=True):
                subset, option = lookup[config]
                family = subset,option[0]
                if subset and family not in seen:
                    chosen.append(config)
                    seen.add(family)
                if len(chosen)==4:
                    break
            shortlisted[group] = chosen
            print("Shortlist",group,chosen,flush=True)
    for repeat in ROUNDS:
        parts = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                 and r["tentative"]=="0"}
        assert set(parts)==set(index)
        train = np.array([i for rid,i in index.items() if parts[rid]=="train"])
        classes, code = np.unique(truth[train],return_inverse=True)
        y = np.full(len(x),-1)
        y[train] = code
        for target in GROUPS:
            ref = baseline[str(repeat),target]
            own = train[groups[train]==target]
            if pilot:
                query = np.array([i for rid,i in index.items() if parts[rid]=="holdout"
                                  and groups[i]==target])
                assert not np.intersect1d(train,query).size
                assert len(query)==int(ref["test_rows"])
                for config in shortlisted[target]:
                    subset,option = lookup[config]
                    pred = classes[predict(x,geometry,groups,y,raw,train,query,
                                           target,subset,option,len(classes))]
                    hits = int((pred==truth[query]).sum())
                    reports.append(dict(repeat=repeat,category=target,configuration=config,
                                        features="+".join(FIELDS[i] for i in subset),
                                        family=option[0],correct=hits,test_rows=len(query),
                                        accuracy=hits/len(query),baseline=float(ref["accuracy"])))
                    outcomes.extend(dict(repeat=repeat,category=target,configuration=config,
                                         row_id=rows[i]["row_id"],actual_spin=truth[i],predicted_spin=p)
                                    for i,p in zip(query,pred))
                continue
            hits = np.zeros(len(candidates),dtype=int)
            order = np.random.default_rng(86100+repeat).permutation(own)
            for valid in np.array_split(order,5):
                fit = train[~np.isin(train,valid)]
                for j,(subset,option) in enumerate(candidates):
                    pred = predict(x,geometry,groups,y,raw,fit,valid,target,subset,option,len(classes))
                    hits[j] += (pred==y[valid]).sum()
            for (subset,option),correct in zip(candidates,hits):
                accuracy = correct/len(own)
                reports.append(dict(repeat=repeat,category=target,configuration=str((subset,option)),
                                    features="+".join(FIELDS[i] for i in subset),
                                    family=option[0],cv_accuracy=accuracy,
                                    gain=accuracy-float(ref["ensemble_cv"])))
            print(repeat,target,len(candidates),"best",hits.max(),len(own),flush=True)
    if reports:
        write_csv("spin_physical_pilot.csv" if pilot else "spin_physical_screen.csv",
                  reports,list(reports[0]))
    if outcomes:
        write_csv("spin_physical_pilot_predictions.csv",outcomes,list(outcomes[0]))
    if not pilot:
        coverage = [dict(category=g,feature=f,available=int(np.isfinite(raw[groups==g,i]).sum()),
                         total=int((groups==g).sum())) for g in GROUPS for i,f in enumerate(FIELDS)]
        write_csv("spin_physical_coverage.csv",coverage,list(coverage[0]))

if __name__=="__main__":
    main()
