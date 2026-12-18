"""Evaluate measured-neighbor separation and pairing gradients on frozen repeats 1-2."""
import csv
import re
from pathlib import Path

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_weak_classifiers import ExtraTreesClassifier, SVC
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def number(row, field):
    try:
        value = float(row.get(field, ""))
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def reliable(master, detail, prop):
    value = number(master, prop + "_keV")
    if not np.isfinite(value):
        return np.nan
    if prop == "pairingGap":
        if master.get("pairingGap_isSystematics", "").lower() == "true":
            return np.nan
    elif not np.isfinite(number(master, prop + "_uncertainty_keV")):
        return np.nan
    fmt = detail.get(prop + ".formats.NDS", "")
    if re.search(r"\b(?:AP|SY|CA|Syst)\b|[#?]", fmt):
        return np.nan
    return value


def measured_features(rows):
    path = Path.home() / "Downloads/nudat/demo/nudat_master_complete.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        full = {(int(r["z"]), int(r["n"])): r for r in csv.DictReader(f)
                if r["level_order"] in ("1", "1.0")}
    master = {(int(r["z"]), int(r["n"])): r for r in read("master_ground_state")}
    out = []
    for row in rows:
        z, n = int(row["z"]), int(row["n"])
        is_eo = row["category"] == "EO"
        axis = 1 if is_eo else 0
        prop = "neutronSeparationEnergy" if is_eo else "protonSeparationEnergy"
        coords = [z, n]
        key = (z, n)
        vals = []
        for offset in (-1, 0, 1):
            neighbor = (z, n + offset) if axis else (z + offset, n)
            vals.append(reliable(master.get(neighbor, {}), full.get(neighbor, {}), prop))
        sminus, scenter, splus = vals
        pvals = [number(master.get((z, n + off) if axis else (z + off, n), {}),
                        "pairingGap_keV") for off in (-1, 0, 1)]
        for off, pv in zip((-1, 0, 1), pvals):
            nr = master.get((z, n + off) if axis else (z + off, n), {})
            if nr.get("pairingGap_isSystematics", "").lower() == "true":
                pvals[off + 1] = np.nan
        pminus, pcenter, pplus = pvals
        # Centered first derivative and local curvature; features use measured masses only.
        sg = (splus - sminus) / 2 if np.isfinite(splus) and np.isfinite(sminus) else np.nan
        sc = splus + sminus - 2 * scenter if np.all(np.isfinite([sminus, scenter, splus])) else np.nan
        pg = (pplus - pminus) / 2 if np.isfinite(pplus) and np.isfinite(pminus) else np.nan
        pc = pplus + pminus - 2 * pcenter if np.all(np.isfinite([pminus, pcenter, pplus])) else np.nan
        # Base coordinates allow the learner to retain shell and global position effects.
        out.append([*coords, sg, sc, pg, pc])
    return np.asarray(out, dtype=float)


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    ix = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(ix) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    truth = np.asarray([r["spin"] for r in rows])
    groups = np.asarray([r["category"] for r in rows])
    x = measured_features(rows)
    splits = read("spin_repeat_10_splits")
    baseline = {(r["repeat"], r["category"]): r for r in read("spin_adaptive_ensemble_scores")}
    settings = {
        "linear": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                         StandardScaler(), LinearSVC(C=0.1, max_iter=5000)),
        "rbf": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler(), SVC(C=5, gamma="scale")),
        "extra_trees": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                               ExtraTreesClassifier(n_estimators=48, min_samples_leaf=2,
                                                                    max_features=1.0, random_state=435,
                                                                    n_jobs=1)),
    }
    reports = []
    for repeat in (1, 2):
        parts = {r["row_id"]: r["partition"] for r in splits
                 if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(parts) == set(ix)
        for group in GROUPS:
            own = np.asarray([i for rid, i in ix.items()
                              if parts[rid] == "train" and groups[i] == group])
            rng = np.random.default_rng(86100 + repeat)
            folds = np.array_split(rng.permutation(own), 5)
            for name, factory in settings.items():
                hits = 0
                for valid in folds:
                    fit = np.setdiff1d(own, valid, assume_unique=False)
                    model = factory()
                    model.fit(x[fit], truth[fit])
                    hits += int((model.predict(x[valid]) == truth[valid]).sum())
                cv = hits / len(own)
                ref = float(baseline[str(repeat), group]["ensemble_cv"])
                reports.append(dict(repeat=repeat, category=group, model=name,
                                    features="z+n+separation_gradient+separation_curvature+pairing_gradient+pairing_curvature",
                                    confirmed_train=len(own), cv_correct=hits, cv_rows=len(own),
                                    cv_accuracy=cv, baseline_cv=ref, gain=cv-ref,
                                    available_separation_gradient=int(np.isfinite(x[own, 2]).sum()),
                                    available_pairing_gradient=int(np.isfinite(x[own, 4]).sum())))
                print(repeat, group, name, hits, len(own), round(cv, 4), flush=True)
    write_csv("spin_physical_gradients_cv.csv", reports, list(reports[0]))


if __name__ == "__main__":
    main()
