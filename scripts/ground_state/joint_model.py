"""Predict ground-state spin and parity jointly from proton and neutron numbers."""
import argparse
import csv
import json

import numpy as np

from parity_model import parity_estimates, parity_settings
from spin_model import CATEGORIES, ROOT, category, estimates, settings, write_csv, write_json


def alternative_estimators():
    import sys

    sys.path.insert(0, str(ROOT / "deps"))
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from spin_model import tree_features

    for features in (np.asarray, tree_features):
        for kind in (RandomForestClassifier, ExtraTreesClassifier):
            for leaf in (1, 3, 6):
                yield features, kind(n_estimators=60, min_samples_leaf=leaf, random_state=700)
        for c in (1, 10, 100):
            for gamma in (.1, .5, 2):
                yield features, make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma))


def candidates(group, coordinates, targets):
    classes, labels = np.unique(targets, return_inverse=True)
    if len(classes) == 1:
        return {"classes": classes.tolist(), "strategy": "constant", "cv_accuracy": 1.0}

    spins = np.array([value[:-1] for value in classes])
    parities = np.array([value[-1] for value in classes])
    spin_classes, spin_index = np.unique(spins, return_inverse=True)
    parity_index = (parities == "-").astype(int)
    options = settings(group)
    parity_options = parity_settings(group)
    joint_hits = np.zeros(len(options))
    spin_hits = np.zeros(len(options))
    parity_hits = np.zeros(len(parity_options))
    folds = []
    fold_indices = []
    for seed in (700, 701, 702, 703):
        for fold in np.array_split(np.random.default_rng(seed).permutation(len(labels)), 5):
            keep = np.ones(len(labels), dtype=bool)
            keep[fold] = False
            fold_indices.append((keep, fold))
            train, query = coordinates[keep], coordinates[fold]
            observed = labels[fold]
            joint = np.array(list(estimates(train, labels[keep], query, len(classes), options)))
            spin = np.array(list(estimates(train, spin_index[labels[keep]], query, len(spin_classes), options)))
            parity = np.array(list(parity_estimates(train, parity_index[labels[keep]], query, parity_options)))
            joint_hits += (joint.argmax(axis=2) == observed).sum(axis=1)
            spin_hits += (spin.argmax(axis=2) == spin_index[observed]).sum(axis=1)
            parity_hits += (parity.argmax(axis=2) == parity_index[observed]).sum(axis=1)
            # Store fold probabilities in single precision to limit memory use.
            folds.append((observed, joint.astype("f"), spin.astype("f"), parity.astype("f")))

    def leaders(hits):
        order = np.argsort(-hits, kind="stable")
        return [order[:1], order[:4], order[:12]]

    best = (-1, None)
    for direct in leaders(joint_hits):
        hits = sum((joint[direct].mean(axis=0).argmax(axis=1) == observed).sum()
                   for observed, joint, _, _ in folds)
        if hits > best[0]:
            best = hits, {"strategy": "direct", "joint_settings": [options[i] for i in direct]}
    for direct in leaders(joint_hits):
        for spin_choice in leaders(spin_hits):
            for parity_choice in leaders(parity_hits):
                for fraction in (0, .25, .5, .75):
                    hits = 0
                    for observed, joint, spin, parity in folds:
                        marginal = spin[spin_choice].mean(axis=0)[:, spin_index]
                        marginal *= parity[parity_choice].mean(axis=0)[:, parity_index]
                        marginal /= marginal.sum(axis=1, keepdims=True)
                        blended = fraction * joint[direct].mean(axis=0) + (1 - fraction) * marginal
                        hits += (blended.argmax(axis=1) == observed).sum()
                    if hits > best[0]:
                        best = hits, {
                            "strategy": "blend",
                            "joint_fraction": fraction,
                            "joint_settings": [options[i] for i in direct] if fraction else [],
                            "spin_settings": [options[i] for i in spin_choice],
                            "parity_settings": [parity_options[i] for i in parity_choice],
                        }
    for spin_choice in leaders(spin_hits):
        for parity_choice in leaders(parity_hits):
            hits = sum(((spin[spin_choice].mean(axis=0).argmax(axis=1) == spin_index[observed])
                        & (parity[parity_choice].mean(axis=0).argmax(axis=1) == parity_index[observed])).sum()
                       for observed, _, spin, parity in folds)
            if hits > best[0]:
                best = hits, {
                    "strategy": "independent",
                    "spin_settings": [options[i] for i in spin_choice],
                    "parity_settings": [parity_options[i] for i in parity_choice],
                }
    if (ROOT / "deps" / "sklearn").is_dir():
        for index, (features, estimator) in enumerate(alternative_estimators()):
            data = features(coordinates)
            hits = 0
            for keep, fold in fold_indices:
                if len(np.unique(labels[keep])) < 2:
                    continue
                estimator.fit(data[keep], labels[keep])
                hits += (estimator.predict(data[fold]) == labels[fold]).sum()
            if hits > best[0]:
                best = hits, {"strategy": "classifier", "classifier_index": index}

    return dict(best[1], classes=classes.tolist(), training_xy=coordinates.tolist(),
                training_y=labels.tolist(), cv_accuracy=best[0] / (4 * len(labels)))


def predict(model, query):
    classes = np.array(model["classes"])
    if model["strategy"] == "constant":
        return np.repeat(classes, len(query))
    x = np.array(model["training_xy"])
    y = np.array(model["training_y"])
    if model["strategy"] == "classifier":
        features, estimator = list(alternative_estimators())[model["classifier_index"]]
        estimator.fit(features(x), y)
        return classes[estimator.predict(features(query))]
    direct = model.get("joint_settings", [])
    if direct:
        joint = sum(estimates(x, y, query, len(classes), direct)) / len(direct)
    if model["strategy"] == "direct":
        return classes[joint.argmax(axis=1)]
    spin_classes, spin_index = np.unique([value[:-1] for value in classes], return_inverse=True)
    parity_index = np.array([int(value[-1] == "-") for value in classes])
    spin = sum(estimates(x, spin_index[y], query, len(set(spin_index)), model["spin_settings"]))
    parity = sum(parity_estimates(x, parity_index[y], query, model["parity_settings"]))
    if model["strategy"] == "independent":
        return np.char.add(spin_classes[spin.argmax(axis=1)], np.array(["+", "-"])[parity.argmax(axis=1)])
    marginal = spin[:, spin_index] * parity[:, parity_index]
    marginal /= marginal.sum(axis=1, keepdims=True)
    fraction = model["joint_fraction"]
    probabilities = fraction * joint + (1 - fraction) * marginal if direct else marginal
    return classes[probabilities.argmax(axis=1)]


def metrics(rows):
    result = {"test_rows": len(rows)}
    for target in ("joint", "spin", "parity"):
        correct = sum(row[f"{target}_correct"] for row in rows)
        result[f"{target}_correct"] = correct
        result[f"{target}_accuracy"] = correct / len(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", nargs=2, type=int, metavar=("Z", "N"))
    args = parser.parse_args()
    if args.predict is not None:
        if min(args.predict) < 0:
            parser.error("Z and N must be nonnegative")
        models = json.loads((ROOT / "joint_models.json").read_text(encoding="utf-8"))
        print(predict(models[category(*args.predict)], np.array([args.predict]))[0])
        return

    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = [*reader.fieldnames, "joint"]
        rows = [dict(row, joint=row["spin"] + row["parity"]) for row in reader
                if row["spin"] and row["parity"] in {"+", "-"}]
    assert all(float(row["level_order"]) == 1 and float(row["level_energy_keV"]) == 0
               for row in rows)
    coordinates = [(int(row["z"]), int(row["n"])) for row in rows]
    assert len(set(coordinates)) == len(rows)
    assert all(category(*xy) == row["category"] for xy, row in zip(coordinates, rows))
    fields_prediction = [*fields, "predicted_joint", "predicted_spin", "predicted_parity",
                         "joint_correct", "spin_correct", "parity_correct"]
    models, by_category, evaluated = {}, {}, []
    for group in CATEGORIES:
        subset = [row for row in rows if row["category"] == group]
        train = [row for row in subset if row["split"] == "train"]
        test = [row for row in subset if row["split"] == "test"]
        x = np.array([(int(row["z"]), int(row["n"])) for row in train])
        query = np.array([(int(row["z"]), int(row["n"])) for row in test])
        model = candidates(group, x, [row["joint"] for row in train])
        models[group] = model
        predictions = [
            dict(row, predicted_joint=label, predicted_spin=label[:-1], predicted_parity=label[-1],
                 joint_correct=int(label == row["joint"]), spin_correct=int(label[:-1] == row["spin"]),
                 parity_correct=int(label[-1] == row["parity"]))
            for row, label in zip(test, predict(model, query))
        ]
        evaluated.extend(predictions)
        by_category[group] = dict(metrics(predictions), train_rows=len(train),
                                  training_cv_joint_accuracy=model["cv_accuracy"],
                                  strategy=model["strategy"])
        if group in ("EO", "OE"):
            reference = {"EO": .716, "OE": .793}[group]
            by_category[group].update(wen_spin_reference=reference,
                                      exceeds_wen_spin=by_category[group]["spin_accuracy"] > reference)
        write_csv(f"joint_{group}_list.csv", subset, fields)
        write_csv(f"joint_{group}_predictions.csv", predictions, fields_prediction)

    write_csv("joint_list.csv", rows, fields)
    write_csv("joint_predictions.csv", sorted(evaluated, key=lambda row: int(row["row_id"])),
              fields_prediction)
    write_json("joint_models.json", models)
    summary = dict(metrics(evaluated), train_rows=len(rows) - len(evaluated), categories=by_category)
    write_json("joint_metrics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
