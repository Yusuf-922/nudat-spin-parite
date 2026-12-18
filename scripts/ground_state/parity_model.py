"""Fit ground-state parity models using proton and neutron numbers."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from spin_model import CATEGORIES, category, estimates, settings, write_csv, write_json

ROOT = Path(__file__).resolve().parent


def parity_settings(group):
    base = settings(group)
    if group in ("EO", "OE"):
        odd = group.index("O")
        for ratio in (.08, .15, .3, .5, 1., 2.):
            for band in (1.1, 2., 3., 5., 8.):
                for barrier in (0, 2, 5, 12):
                    base.append(("odd_kernel", odd, ratio, band, barrier))
                    for cut in (62, 66, 70):
                        for strength in (.15, .4, .8):
                            base.append(("odd_prior", odd, ratio, band, barrier, cut, strength))
    if group == "OO":
        base.append(("oo_shell", 1.5, 4.))
    return base


def parity_estimates(x, y, query, options):
    regular = [option for option in options if option is None or option[0] not in ("odd_kernel", "odd_prior", "oo_shell")]
    regular_probabilities = iter(estimates(x, y, query, 2, regular))
    for option in options:
        if option is None or option[0] not in ("odd_kernel", "odd_prior", "oo_shell"):
            yield next(regular_probabilities)
            continue
        if option[0] == "oo_shell":
            _, ratio, band = option
            z_edges = (2, 8, 20, 44, 50, 66, 82)
            n_edges = (2, 8, 20, 40, 50, 66, 82, 108, 126, 150, 180)
            train_sign = 1 - 2 * ((np.searchsorted(z_edges, x[:, 0])
                                   + np.searchsorted(n_edges, x[:, 1])) % 2)
            query_sign = 1 - 2 * ((np.searchsorted(z_edges, query[:, 0])
                                   + np.searchsorted(n_edges, query[:, 1])) % 2)
            delta = query[:, None] - x
            weights = np.exp(-np.hypot(ratio * delta[:, :, 0], delta[:, :, 1]) / band)
            score = query_sign * (weights @ ((1 - 2 * y) * train_sign))
            positive = .5 + .5 * score / weights.sum(axis=1)
            yield np.column_stack((positive, 1 - positive))
            continue
        name, odd, ratio, band, barrier, *prior_settings = option
        even = 1 - odd
        delta = query[:, None] - x
        shell_edges = (2, 8, 20, 28, 50, 82, 126)
        shell_change = (np.searchsorted(shell_edges, query[:, odd])[:, None]
                        != np.searchsorted(shell_edges, x[:, odd]))
        distance = np.hypot(delta[:, :, odd], ratio * delta[:, :, even]) + barrier * shell_change
        weights = np.exp(-distance / band)
        signed_votes = weights @ (1 - 2 * y)
        total_weight = weights.sum(axis=1)
        if name == "odd_prior":
            cut, strength = prior_settings
            boundaries = (2, 8, 20, 40, 50, cut, 82, 114, 126, 154, 180)
            prior_sign = 1 - 2 * (np.searchsorted(boundaries, query[:, odd]) % 2)
            signed_votes += strength * prior_sign
            total_weight += strength
        positive = .5 + .5 * signed_votes / total_weight
        yield np.column_stack((positive, 1 - positive))

def fit(group, x, labels):
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) == 1:
        return dict(classes=classes.tolist(), settings=[], cv_accuracy=1.,
                    training_xy=x.tolist(), training_y=y.tolist())
    candidates = parity_settings(group)
    hits = np.zeros(len(candidates))
    seeds = (130, 461, 902, 2300, 83)
    for seed in seeds:
        assignment = np.random.default_rng(seed).permutation(len(x)) % 5
        fold_indices = [np.flatnonzero(assignment == fold) for fold in range(5)]
        for fold in fold_indices:
            keep = np.ones(len(x), dtype=bool)
            keep[fold] = False
            probabilities = np.asarray(list(parity_estimates(x[keep], y[keep], x[fold], candidates)))
            for i, p in enumerate(probabilities):
                hits[i] += (p.argmax(axis=1) == y[fold]).sum()
    best = max(hits)
    denominator = len(seeds) * len(x)
    chosen = [int(hits.argmax())]
    return dict(classes=classes.tolist(), settings=[candidates[i] for i in chosen],
                cv_accuracy=best / denominator,
                best_candidate_cv_accuracy=best / denominator,
                training_xy=x.tolist(), training_y=y.tolist())


def predict(model, query):
    classes = np.asarray(model["classes"])
    if len(classes) == 1:
        return np.repeat(classes, len(query))
    predictions = parity_estimates(np.asarray(model["training_xy"]), np.asarray(model["training_y"]),
                                   query, model["settings"])
    return classes[sum(predictions).argmax(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", nargs=2, type=int, metavar=("Z", "N"))
    args = parser.parse_args()
    if args.predict:
        models = json.loads((ROOT / "parity_models.json").read_text(encoding="utf-8"))
        print(predict(models[category(*args.predict)], np.array([args.predict]))[0])
        return
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [dict(row, category=category(int(row["z"]), int(row["n"])))
                for row in reader if row["parity"] in {"+", "-"}]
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
        labels = [row["parity"] for row in train]
        models[group] = model = fit(group, x, labels)
        predictions = predict(model, q)
        evaluated = [dict(row, predicted_parity=label, correct=int(label == row["parity"]))
                     for row, label in zip(test, predictions)]
        all_predictions.extend(evaluated)
        correct = sum(row["correct"] for row in evaluated)
        training_mode = max(sorted(set(labels)), key=labels.count)
        metrics[group] = dict(train_rows=len(train), test_rows=len(test), correct=correct,
                              accuracy=correct / len(test),
                              mode_accuracy=sum(r["parity"] == training_mode for r in test) / len(test),
                              best_candidate_cv_accuracy=model.get("best_candidate_cv_accuracy", 1.),
                              selected_model_cv_accuracy=model["cv_accuracy"])
        write_csv(f"parity_{group}_list.csv", subset, fields)
        write_csv(f"parity_{group}_predictions.csv", evaluated, [*fields, "predicted_parity", "correct"])
    write_csv("parity_list.csv", rows, fields)
    write_csv("parity_predictions.csv", sorted(all_predictions, key=lambda r: int(r["row_id"])),
              [*fields, "predicted_parity", "correct"])
    write_json("parity_models.json", models)
    total_correct = sum(m["correct"] for m in metrics.values())
    total_test = len(all_predictions)
    summary = dict(train_rows=len(rows) - total_test, test_rows=total_test, correct=total_correct,
                   accuracy=total_correct / total_test, categories=metrics)
    write_json("parity_metrics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
