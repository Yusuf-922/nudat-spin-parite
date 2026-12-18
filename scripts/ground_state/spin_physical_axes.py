"""Train-only spin CV for species-aware measured energy features.

Uses only confirmed-spin train rows from frozen repeats 1 and 2.  Coordinates
are absolute (Z, N); the measured-input variants are pooled scaling, scaling
within proton/neutron species, and a hard species gate on kernel votes.
"""
import numpy as np

from spin_adaptive import SHAPES, votes
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import measurements, FIELDS
from spin_valence_screen import PARAMS

# Separation and pairing only. The screen's measurement helper already selects
# neutron separation for EO and proton separation otherwise, and removes
# systematics-only values.
FEATURES = (0, 1)
SUBSETS = ((0,), (1,), (0, 1))
MODES = ("pooled", "species", "hard_species")
STRENGTHS = (1., 3.)
SETTINGS = [p for p in PARAMS if p in (
    (2., 5., .35, 0., 12., "both"),
    (5., 5., .35, 0., 12., "both"),
)]
SHAPE_INDICES = (0, 3, 4)  # fixed-width and two adaptive-neighbor kernels


def species(groups):
    """Follow the measurement helper's neutron-EO / proton-other convention."""
    return np.where(groups == "EO", "neutron", "proton")


def transform(raw, fit, species_labels, mode):
    values = raw[:, FEATURES].copy()
    centers, scales = {}, {}
    pools = ("all",) if mode == "pooled" else ("neutron", "proton")
    for label in pools:
        selected = fit if label == "all" else fit[species_labels[fit] == label]
        centers[label], scales[label] = [], []
        for col in range(values.shape[1]):
            observed = values[selected, col]
            observed = observed[np.isfinite(observed)]
            if len(observed):
                q25, med, q75 = np.percentile(observed, [25, 50, 75])
                scale = q75 - q25
                centers[label].append(med)
                scales[label].append(scale if scale > 0 else 1.)
            else:
                centers[label].append(0.)
                scales[label].append(1.)
    scaled = np.full_like(values, np.nan, dtype=float)
    for label in np.unique(species_labels):
        mask = species_labels == label
        stat_label = "all" if mode == "pooled" else label
        scaled[mask] = ((values[mask] - np.asarray(centers[stat_label])) /
                        np.asarray(scales[stat_label]))
    return np.clip(scaled, -8., 8.)


def physical_distance(raw, fit, query, subset, mode, species_labels, strength):
    scaled = transform(raw, fit, species_labels, mode)
    scaled = scaled[:, subset]
    q, t = scaled[query], scaled[fit]
    shared = np.isfinite(q[:, None, :]) & np.isfinite(t[None, :, :])
    count = shared.sum(axis=2)
    diff = np.where(shared, np.abs(q[:, None, :] - t[None, :, :]), 0.)
    return strength * np.divide(diff.sum(axis=2), count,
                                out=np.zeros_like(count, dtype=float), where=count > 0)


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    row_index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(row_index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    # Absolute nuclear coordinates, deliberately not odd/even axis reordering.
    x = np.asarray([(int(r["z"]), int(r["n"])) for r in rows], dtype=int)
    group = np.asarray([r["category"] for r in rows])
    species_labels = species(group)
    truth = np.asarray([r["spin"] for r in rows])
    raw = measurements(rows)
    split_rows = read("spin_repeat_10_splits")
    records = []

    for repeat in (1, 2):
        part = {r["row_id"]: r["partition"] for r in split_rows
                if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(part) == set(row_index)
        train = np.asarray([i for rid, i in row_index.items() if part[rid] == "train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        y = np.full(len(rows), -1, dtype=int)
        y[train] = encoded
        onehot = np.eye(len(classes))[y[train]]

        for target in ("EO", "OE"):
            own = train[group[train] == target]
            target_species = "neutron" if target == "EO" else "proton"
            order = np.random.default_rng(86100 + repeat).permutation(own)
            configs = [(subset, mode, strength, setting, shape)
                       for subset in SUBSETS for mode in MODES
                       for strength in STRENGTHS for setting in range(len(SETTINGS))
                       for shape in SHAPE_INDICES]
            hits = np.zeros(len(configs), dtype=int)
            for fold in np.array_split(order, 5):
                fit = train[~np.isin(train, fold)]
                valid = fold
                train_labels = np.eye(len(classes))[y[fit]]
                for ci, (subset, mode, strength, setting_index, shape_index) in enumerate(configs):
                    extra = physical_distance(raw, fit, valid, subset, mode,
                                              species_labels, strength)
                    sample_weight = None
                    if mode == "hard_species":
                        sample_weight = (species_labels[fit] == target_species).astype(float)
                    predictions = list(votes(
                        x[fit], group[fit], train_labels, x[valid], target,
                        [SETTINGS[setting_index]], extra_distance=extra,
                        sample_weight=sample_weight,
                    ))
                    hits[ci] += int((predictions[shape_index] == y[valid]).sum())

            for (subset, mode, strength, setting_index, shape_index), correct in zip(configs, hits):
                records.append(dict(
                    repeat=repeat, category=target, species=target_species,
                    features="+".join(FIELDS[i] for i in subset),
                    normalization=mode, strength=strength,
                    kernel_setting=SETTINGS[setting_index],
                    shape=SHAPES[shape_index],
                    correct=int(correct), train_rows=len(own),
                    cv_accuracy=correct / len(own), confirmed_only=True,
                    holdout_used=False,
                ))
            print(repeat, target, len(configs), "best", int(hits.max()),
                  "rows", len(own), flush=True)

    write_csv("spin_physical_axes_screen.csv", records, list(records[0]))


if __name__ == "__main__":
    main()
