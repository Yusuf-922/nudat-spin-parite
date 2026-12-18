"""Fit ground-state spin models using proton and neutron numbers."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("EE", "EO", "OE", "OO")
SHELLS = np.array([2, 8, 20, 28, 50, 82, 126])


def category(z, n):
    return CATEGORIES[2 * (z % 2) + n % 2]


def settings(group):
    odd = group.index("O") if group in ("EO", "OE") else None
    ratios = ((1, 1), (1, 2), (2, 1), (1, 4), (4, 1), (1, 8), (8, 1))
    if odd is not None:
        ratios += tuple((ratio, 1) if odd == 0 else (1, ratio)
                        for ratio in (16, 32))
    kernels = itertools.product(ratios, (0.65, 1.4, 2.5, 4, 8, 16),
                                (0, 2, 6), (1, 2))
    trees = itertools.product(("tree",), (2, 4, 6, 10), (2, 4, 8), (0, 1))
    shells = []
    if odd is not None:
        anisotropic = [(ratio, 1) if odd == 0 else (1, ratio)
                       for ratio in (2, 4, 8, 16)]
        shells = itertools.product(("shell",), anisotropic, (1, 3, 8),
                                   (0, 4, 12), (0, 2), (2, 3, 5))
    return [None, *kernels, *trees, *shells]

def tree_probabilities(x, y, query, num_classes, depth, leaf):
    def branch(x, y, q, remaining):
        counts = np.bincount(y, minlength=num_classes)
        prior = counts / len(y)
        if remaining == 0 or len(y) < 2 * leaf or np.count_nonzero(counts) == 1:
            return np.broadcast_to(prior, (len(q), num_classes))
        best = None
        best_score = (counts @ counts) / len(y)
        for axis in range(x.shape[1]):
            order = np.argsort(x[:, axis], kind="stable")
            ordered = x[order, axis]
            split = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
            split = split[(split >= leaf) & (split <= len(y) - leaf)]
            if len(split) == 0:
                continue
            left = np.cumsum(np.eye(num_classes)[y[order]], axis=0)[split - 1]
            right = counts - left
            scores = (left ** 2).sum(axis=1) / split + (right ** 2).sum(axis=1) / (len(y) - split)
            i = int(scores.argmax())
            if scores[i] > best_score + 1e-10:
                best_score = scores[i]
                best = axis, (ordered[split[i] - 1] + ordered[split[i]]) / 2
        if best is None:
            return np.broadcast_to(prior, (len(q), num_classes))
        axis, threshold = best
        left = x[:, axis] <= threshold
        query_left = q[:, axis] <= threshold
        result = np.empty((len(q), num_classes))
        for mask, query_mask in ((left, query_left), (~left, ~query_left)):
            if query_mask.any():
                result[query_mask] = branch(x[mask], y[mask], q[query_mask], remaining - 1)
        return result

    return branch(x, y, query, depth)


def tree_features(x):
    shell = np.searchsorted(SHELLS, x, side="right")
    edges = np.r_[0, SHELLS, 184]
    return np.column_stack((x, x[:, 1] - x[:, 0],
                            x - edges[shell], edges[shell + 1] - x))


def estimates(x, y, query, num_classes, options):
    delta = np.abs(query[:, None] - x)
    crosses_shell = np.abs(np.searchsorted(SHELLS, query, side="right")[:, None]
                           - np.searchsorted(SHELLS, x, side="right"))
    one_hot = np.eye(num_classes)[y]
    subshells = np.array([2, 8, 14, 20, 28, 40, 50, 64, 82, 92, 126])
    crosses_subshell = np.abs(np.searchsorted(subshells, query, side="right")[:, None]
                              - np.searchsorted(subshells, x, side="right"))
    imbalance = np.abs((query[:, 1] - query[:, 0])[:, None] - (x[:, 1] - x[:, 0]))
    for option in options:
        if option is None:
            yield np.broadcast_to(one_hot.mean(axis=0), (len(query), num_classes))
            continue
        if option[0] == "tree":
            _, depth, leaf, shells = option
            yield tree_probabilities(tree_features(x) if shells else x, y,
                                     tree_features(query) if shells else query,
                                     num_classes, depth, leaf)
            continue
        if option[0] == "shell":
            _, weights, width, barrier, skew, power = option
            distance = ((delta + barrier * crosses_subshell) * weights).sum(axis=2)
            votes = (1 + (distance + skew * imbalance) / width) ** -power @ one_hot
            yield votes / votes.sum(axis=1, keepdims=True)
            continue
        weights, width, barrier, norm = option
        scaled = delta * weights
        if norm == 1:
            distance = scaled.sum(axis=2)
        else:
            distance = np.sqrt((scaled ** 2).sum(axis=2))
        distance += barrier * (crosses_shell * weights).sum(axis=2)
        log_weight = -distance / width
        votes = np.exp(log_weight - log_weight.max(axis=1, keepdims=True)) @ one_hot
        yield votes / votes.sum(axis=1, keepdims=True)


def fit(group, x, labels):
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) == 1:
        return dict(classes=classes.tolist(), settings=[], cv_accuracy=1.,
                    training_xy=x.tolist(), training_y=y.tolist())
    candidates = settings(group)
    hits = np.zeros(len(candidates))
    loss = np.zeros(len(candidates))
    folds = []
    for seed in (700, 701, 702, 703):
        for fold in np.array_split(np.random.default_rng(seed).permutation(len(x)), 5):
            keep = np.ones(len(x), dtype=bool)
            keep[fold] = False
            probabilities = np.asarray(list(estimates(x[keep], y[keep], x[fold], len(classes), candidates)))
            folds.append((y[fold], probabilities))
            for i, p in enumerate(probabilities):
                hits[i] += (p.argmax(axis=1) == y[fold]).sum()
                loss[i] -= np.log(np.maximum(p[np.arange(len(fold)), y[fold]], 1e-12)).sum()
    best = max(hits)
    good = np.flatnonzero(hits >= best - max(2, 0.01 * len(x) * 4))
    chosen = [0] if hits[0] >= best - 0.03 * 4 * len(x) else sorted(good, key=lambda i: (loss[i], -hits[i]))[:8]
    selected_hits = sum((p[chosen].mean(axis=0).argmax(axis=1) == actual).sum()
                        for actual, p in folds)
    return dict(classes=classes.tolist(), settings=[candidates[i] for i in chosen],
                cv_accuracy=selected_hits / (4 * len(x)),
                best_candidate_cv_accuracy=best / (4 * len(x)),
                training_xy=x.tolist(), training_y=y.tolist())


def predict(model, query):
    classes = np.asarray(model["classes"])
    if len(classes) == 1:
        return np.repeat(classes, len(query))
    predictions = estimates(np.asarray(model["training_xy"]), np.asarray(model["training_y"]),
                            query, len(classes), model["settings"])
    return classes[sum(predictions).argmax(axis=1)]


def write_csv(filename, rows, fields):
    with (ROOT / filename).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(filename, value):
    (ROOT / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", nargs=2, type=int, metavar=("Z", "N"))
    args = parser.parse_args()
    if args.predict:
        models = json.loads((ROOT / "spin_models.json").read_text(encoding="utf-8"))
        print(predict(models[category(*args.predict)], np.array([args.predict]))[0])
        return
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [dict(row, category=category(int(row["z"]), int(row["n"])))
                for row in reader if row["spin"]]
    assert all(float(row["level_order"]) == 1 and float(row["level_energy_keV"]) == 0 and not row.get("energy_offset")
               for row in rows)
    coordinates = [(int(row["z"]), int(row["n"])) for row in rows]
    assert len(set(coordinates)) == len(rows)
    models, metrics, all_predictions = {}, {}, []
    for group in CATEGORIES:
        subset = [row for row in rows if row["category"] == group]
        train = [row for row in subset if row["split"] == "train"]
        test = [row for row in subset if row["split"] == "test"]
        x = np.array([(int(row["z"]), int(row["n"])) for row in train])
        q = np.array([(int(row["z"]), int(row["n"])) for row in test])
        labels = [row["spin"] for row in train]
        models[group] = model = fit(group, x, labels)
        predictions = predict(model, q)
        evaluated = [dict(row, predicted_spin=label, correct=int(label == row["spin"]))
                     for row, label in zip(test, predictions)]
        all_predictions.extend(evaluated)
        correct = sum(row["correct"] for row in evaluated)
        training_mode = max(sorted(set(labels)), key=labels.count)
        metrics[group] = dict(train_rows=len(train), test_rows=len(test), correct=correct,
                              accuracy=correct / len(test),
                              mode_accuracy=sum(r["spin"] == training_mode for r in test) / len(test),
                              best_candidate_cv_accuracy=model.get("best_candidate_cv_accuracy", 1.),
                              selected_model_cv_accuracy=model["cv_accuracy"])
        if group in ("EO", "OE"):
            metrics[group]["reference_accuracy"] = {"EO": .716, "OE": .793}[group]
            metrics[group]["exceeds_reference"] = correct / len(test) > metrics[group]["reference_accuracy"]
        write_csv(f"spin_{group}_list.csv", subset, fields)
        write_csv(f"spin_{group}_predictions.csv", evaluated, [*fields, "predicted_spin", "correct"])
    write_csv("spin_list.csv", rows, fields)
    write_csv("spin_predictions.csv", sorted(all_predictions, key=lambda r: int(r["row_id"])),
              [*fields, "predicted_spin", "correct"])
    write_json("spin_models.json", models)
    total_correct = sum(m["correct"] for m in metrics.values())
    total_test = len(all_predictions)
    summary = dict(train_rows=len(rows) - total_test, test_rows=total_test, correct=total_correct,
                   accuracy=total_correct / total_test, categories=metrics)
    write_json("spin_metrics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()





