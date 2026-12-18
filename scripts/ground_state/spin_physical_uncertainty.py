"""Reliability-weight measured-physics distances using reported uncertainties.

Uses only confirmed-spin training rows from frozen repeat-1/2 partitions. The
alpha=0 rows exactly recover spin_physical_screen's scaled physical-distance
term for a matching subset and kernel setting.
"""
import csv
import re
from itertools import combinations, product
from pathlib import Path

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import FIELDS, SETTINGS, build_inputs, key, measurements, numeric, scales
from spin_transfer import coordinates
from spin_valence_screen import structure

ROUNDS = (1, 2)
# Focused feature grid: the three most interpretable measured observables,
# with combinations to test whether uncertainty weighting composes.
PHYS = (1, 2, 3)  # pairing, excitation, deformation
SUBSETS = [s for n in range(1, 4) for s in combinations(PHYS, n)]
ALPHAS = (0., .5, 2., 8.)
KERNEL_SETTINGS = tuple(s for s in SETTINGS if s[0] == "kernel")


def uncertainties(rows):
    """Return sigmas in each feature's native scale, using screen filters."""
    source = Path.home() / "Downloads/nudat/demo/nudat_master_complete.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        full = {key(r): r for r in csv.DictReader(stream)
                if r["level_order"] in ("1", "1.0")}
    ground = {key(r): r for r in read("master_ground_state")}
    out = []
    for row in rows:
        z, n = key(row)
        g, detail = ground[z, n], full[z, n]
        neutron = row["category"] == "EO"
        separation = ("neutron" if neutron else "proton") + "SeparationEnergy"
        sv = numeric(g, separation + "_keV")
        if re.search(r"\b(?:AP|SY|CA|Syst)\b|[#?]", detail[separation + ".formats.NDS"]):
            sv = np.nan
        su = numeric(g, separation + "_uncertainty_keV") if np.isfinite(sv) else np.nan
        pv = numeric(g, "pairingGap_keV")
        if g["pairingGap_isSystematics"].lower() == "true" or re.search(
                r"\b(?:AP|SY|CA|Syst)\b|[#?]", detail["pairingGap.formats.NDS"]):
            pv = np.nan
        pu = numeric(g, "pairingGap_uncertainty_keV") if np.isfinite(pv) else np.nan
        ev = numeric(g, "firstExcitedStateEnergy_keV")
        eu0 = numeric(g, "firstExcitedStateEnergy_uncertainty_keV")
        if not np.isfinite(eu0) or ev <= 0:
            ev, eu = np.nan, np.nan
        else:
            eu = eu0 / (1. + ev)  # delta-method sigma for log(1 + E)
        neighbor = ground.get((z, n - 1) if neutron else (z - 1, n), {})
        dv = numeric(neighbor, "quadrupoleDeformation")
        du = numeric(neighbor, "quadrupoleDeformation_uncertainty")
        if not np.isfinite(du):
            dv, du = np.nan, np.nan
        # Separation is retained as an audit/control column even though this
        # focused grid uses pairing, excitation and deformation.
        out.append((su, pu, eu, du))
    return np.array(out)


def physical_predict(x, geometry, groups, y, raw, sigma, train, valid,
                     target, subset, setting, alpha, nclasses):
    width, ratio, strength, transfer = setting[1:]
    features = scales(raw[:, subset], train)
    # Standardize uncertainty to the same training IQR as its feature.
    sig = np.empty((len(raw), len(subset)))
    for j, feature in enumerate(subset):
        finite = raw[train, feature][np.isfinite(raw[train, feature])]
        iqr = np.diff(np.percentile(finite, [25, 75]))[0] if len(finite) else 1.
        sig[:, j] = sigma[:, feature] / (iqr if iqr > 0 else 1.)
    delta = abs(x[valid, None] - x[train])
    distance = delta @ [ratio, 1.]
    distance += 8 * abs(geometry[valid, None, 2:4] - geometry[train, 2:4]).sum(axis=2)
    if subset:
        physical = abs(features[valid, None] - features[train])
        # Median reported uncertainty (in IQR units) anchors alpha. A missing
        # uncertainty leaves that pair unattenuated rather than dropping data.
        for j, feature in enumerate(subset):
            observed = sig[train, j][np.isfinite(sig[train, j])]
            ref = np.median(observed) if len(observed) else 0.
            if alpha and ref > 0:
                pair_sigma = np.sqrt(sig[valid, None, j] ** 2 + sig[train, j][None, :] ** 2)
                reliability = 1. / np.sqrt(1. + alpha * (pair_sigma / ref) ** 2)
                reliability = np.where(np.isfinite(reliability), reliability, 1.)
                physical[:, :, j] *= reliability
        distance += strength * np.nan_to_num(physical, nan=0.).sum(axis=2) / len(subset)
    logw = -distance / width + np.log(np.where(groups[train] == target, 1., transfer))
    weights = np.exp(logw - logw.max(axis=1, keepdims=True))
    return (weights @ np.eye(nclasses)[y[train]]).argmax(axis=1)


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows) == len({key(r) for r in rows})
    x = coordinates(rows)
    groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    raw = measurements(rows)
    sigma = uncertainties(rows)
    geometry = build_inputs(x, groups)
    # Values come directly from the shared physical-screen measurements;
    # sigma is aligned to its four columns and gated by the same value filters.
    assert raw.shape == sigma.shape
    splits = read("spin_repeat_10_splits")
    baseline = {(r["repeat"], r["category"]): r
                for r in read("spin_adaptive_ensemble_scores")}
    reports = []
    for repeat in ROUNDS:
        parts = {r["row_id"]: r["partition"] for r in splits
                 if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(parts) == set(index)
        train = np.array([i for rid, i in index.items() if parts[rid] == "train"])
        classes, code = np.unique(truth[train], return_inverse=True)
        y = np.full(len(x), -1)
        y[train] = code
        for target in GROUPS:
            own = train[groups[train] == target]
            order = np.random.default_rng(86100 + repeat).permutation(own)
            folds = np.array_split(order, 5)
            base_score = float(baseline[str(repeat), target]["ensemble_cv"])
            for subset, setting, alpha in product(SUBSETS, KERNEL_SETTINGS, ALPHAS):
                correct = 0
                for valid in folds:
                    fit = train[~np.isin(train, valid)]
                    pred = physical_predict(x, geometry, groups, y, raw, sigma,
                                            fit, valid, target, subset, setting,
                                            alpha, len(classes))
                    correct += int((pred == y[valid]).sum())
                accuracy = correct / len(own)
                reports.append(dict(repeat=repeat, category=target,
                                    features="+".join(FIELDS[i] for i in subset),
                                    configuration=str(setting), alpha=alpha,
                                    correct=correct, rows=len(own), cv_accuracy=accuracy,
                                    delta_vs_no_uncertainty="", delta_vs_adaptive=accuracy-base_score,
                                    adaptive_cv=base_score))
            print(repeat, target, "done", flush=True)
    # Within each repeat/group/configuration, annotate uncertainty gain over
    # the matching alpha=0 configuration (fair paired comparison).
    paired = {(r["repeat"], r["category"], r["features"], r["configuration"]): r
              for r in reports if r["alpha"] == 0.}
    for r in reports:
        base = paired[r["repeat"], r["category"], r["features"], r["configuration"]]
        r["delta_vs_no_uncertainty"] = r["cv_accuracy"] - base["cv_accuracy"]
    write_csv("spin_physical_uncertainty.csv", reports, list(reports[0]))
    best = []
    for repeat in ROUNDS:
        for target in GROUPS:
            items = [r for r in reports if r["repeat"] == repeat and r["category"] == target]
            for r in sorted(items, key=lambda q: (q["cv_accuracy"], -q["alpha"]), reverse=True)[:12]:
                best.append(r)
    write_csv("spin_physical_uncertainty_best.csv", best, list(best[0]))
    summary = []
    for repeat in ROUNDS:
        for target in GROUPS:
            for feature_set in sorted({r["features"] for r in reports}):
                for alpha in ALPHAS:
                    items = [r for r in reports if r["repeat"] == repeat and
                             r["category"] == target and r["features"] == feature_set and
                             r["alpha"] == alpha]
                    if not items:
                        continue
                    summary.append(dict(repeat=repeat, category=target, features=feature_set,
                                        alpha=alpha, configs=len(items),
                                        mean_cv=np.mean([r["cv_accuracy"] for r in items]),
                                        mean_gain_vs_alpha0=np.mean([r["delta_vs_no_uncertainty"] for r in items]),
                                        best_cv=max(r["cv_accuracy"] for r in items),
                                        best_gain_vs_alpha0=max(r["delta_vs_no_uncertainty"] for r in items)))
    write_csv("spin_physical_uncertainty_summary.csv", summary, list(summary[0]))
    coverage = [dict(category=g, feature=FIELDS[i], measured=int(np.isfinite(raw[groups == g, i]).sum()),
                     uncertainty=int(np.isfinite(sigma[groups == g, i]).sum()), total=int((groups == g).sum()))
                for g in GROUPS for i in (1, 2, 3)]
    write_csv("spin_physical_uncertainty_coverage.csv", coverage, list(coverage[0]))
    print("rows", len(reports), "best grouped")
    for group in GROUPS:
        for repeat in ROUNDS:
            top = sorted((r for r in reports if r["repeat"] == repeat and r["category"] == group),
                         key=lambda r: r["cv_accuracy"], reverse=True)[0]
            print(repeat, group, top)


if __name__ == "__main__":
    main()
