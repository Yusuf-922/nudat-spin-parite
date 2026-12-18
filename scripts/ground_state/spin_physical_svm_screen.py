"""Screen training-scaled physical-feature SVMs on frozen confirmed-label folds."""
from itertools import combinations, product

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_screen import FIELDS, measurements
from spin_transfer import coordinates
from spin_weak_classifiers import SVC


PAIRS = list(combinations(range(4), 2))
PHYSICAL = [("physical", tuple(range(4)), gate, None)
            for gate in (0.1, 0.25, 0.5)]
SHELL = [("shell", (), 0.0, (ratio, width))
         for ratio, width in product((1.0, 4.0), (5.0, 12.0))]
PAIRED = [("shell_physical", subset, gate, (ratio, width))
          for subset in PAIRS + [tuple(range(4))]
          for gate in (0.1, 0.25, 0.5)
          for ratio, width in product((1.0, 4.0), (5.0, 12.0))]
MODEL_FEATURES = SHELL + PHYSICAL + PAIRED
SETTINGS = list(product((3.0, 10.0), (0.5,), (0.35, 1.0)))


def scaled_features(raw, shell, group, fit, mode, subset, gate, shell_scale):
    """Construct features using only fit-fold medians, IQRs, and coverage."""
    columns = []
    if mode in ("shell", "shell_physical"):
        ratio, width = shell_scale
        columns.extend((shell * np.array([ratio / width, 1.0 / width])).T)
        columns.append((group == "OE").astype(float) * 0.5)
    if subset:
        selected = raw[:, subset]
        train_values = selected[fit]
        available = np.isfinite(train_values)
        coverage = available.mean(axis=0)
        median = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
                           for col in train_values.T])
        iqr = np.array([np.diff(np.percentile(col[np.isfinite(col)], [25, 75]))[0]
                        if np.isfinite(col).any() else 1.0 for col in train_values.T])
        iqr = np.where(iqr > 0, iqr, 1.0)
        normalized = np.clip((selected - median) / iqr, -8, 8)
        # Sparse inputs contribute less; the missingness channel lets the model
        # distinguish an absent measurement from a measured value at the median.
        normalized = np.nan_to_num(normalized, nan=0.0) * np.sqrt(coverage)
        missing = (~np.isfinite(selected)).astype(float) * np.sqrt(1.0 - coverage) * 0.5
        columns.extend((gate * normalized).T)
        columns.extend((gate * missing).T)
    return np.column_stack(columns)


def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    raw = measurements(rows)
    shell = coordinates(rows).astype(float)
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    splits = read("spin_repeat_10_splits")
    report = []

    for repeat in (1, 2):
        partition = {r["row_id"]: r["partition"] for r in splits
                     if r["repeat"] == str(repeat) and r["tentative"] == "0"}
        assert set(partition) == set(index)
        train = np.array([i for row_id, i in index.items() if partition[row_id] == "train"])
        classes, encoded = np.unique(truth[train], return_inverse=True)
        y = np.full(len(rows), -1, dtype=int)
        y[train] = encoded

        for target in GROUPS:
            own = train[group[train] == target]
            folds = np.array_split(np.random.default_rng(86100 + repeat).permutation(own), 5)
            hits = np.zeros((len(MODEL_FEATURES), len(SETTINGS)), dtype=int)
            for valid in folds:
                fit = train[~np.isin(train, valid)]
                for j, (mode, subset, gate, shell_scale) in enumerate(MODEL_FEATURES):
                    matrix = scaled_features(raw, shell, group, fit, mode, subset, gate,
                                             shell_scale)
                    for k, (c, gamma, transfer) in enumerate(SETTINGS):
                        use = (group[fit] == target) | (transfer > 0)
                        weights = np.where(group[fit] == target, 1.0, transfer)
                        model = SVC(C=c, gamma=gamma)
                        model.fit(matrix[fit][use], y[fit][use], sample_weight=weights[use])
                        hits[j, k] += int((model.predict(matrix[valid]) == y[valid]).sum())

            total = len(own)
            for (mode, subset, gate, shell_scale), config_hits in zip(MODEL_FEATURES, hits):
                for (c, gamma, transfer), correct in zip(SETTINGS, config_hits):
                    report.append(dict(
                        repeat=repeat, category=target, mode=mode,
                        features="+".join(FIELDS[i] for i in subset),
                        availability_weighted=bool(subset), gate=gate,
                        shell_ratio=shell_scale[0] if shell_scale else "",
                        shell_width=shell_scale[1] if shell_scale else "", C=c, gamma=gamma,
                        transfer=transfer, correct=int(correct), rows=total,
                        cv_accuracy=correct / total))
            current = report[-len(MODEL_FEATURES) * len(SETTINGS):]
            best = max(current,
                       key=lambda r: (r["cv_accuracy"], r["mode"] == "shell"))
            base = max((r for r in current if r["mode"] == "shell"),
                       key=lambda r: r["cv_accuracy"])
            print(repeat, target, "best", best, "shell", base["cv_accuracy"], flush=True)

    write_csv("spin_physical_svm_screen.csv", report, list(report[0]))


if __name__ == "__main__":
    main()
