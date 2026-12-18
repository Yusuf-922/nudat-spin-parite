"""Secondary 75/25 ground-state spin experiment with a prespecified seed."""
import csv
import json

import numpy as np

from spin_model import ROOT, fit, predict, write_csv, write_json


def main():
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    models, assignments, predictions = {}, [], []
    seed = 4921
    rng = np.random.default_rng(seed)
    output = {"seed": seed, "validation_fraction": .25, "categories": {}}
    for group in ("EE", "EO", "OE", "OO"):
        subset = [row for row in rows if row["category"] == group and row["spin"]]
        order = rng.permutation(len(subset))
        x = np.array([(int(row["z"]), int(row["n"])) for row in subset])[order]
        y = np.array([row["spin"] for row in subset])[order]
        split = int(.75 * len(subset))
        models[group] = model = fit(group, x[:split], y[:split])
        estimated = predict(model, x[split:])
        subset = [dict(subset[i], experiment_split="train" if j < split else "validation")
                  for j, i in enumerate(order)]
        assignments.extend(subset)
        predictions.extend(dict(row, predicted_spin=prediction, correct=int(prediction == row["spin"]))
                           for row, prediction in zip(subset[split:], estimated))
        hit = int((estimated == y[split:]).sum())
        reference = {"EO": .716, "OE": .793}.get(group)
        output["categories"][group] = {
            "train_rows": split, "validation_rows": len(y) - split, "correct": hit,
            "accuracy": hit / (len(y) - split), "selected_model_cv_accuracy": model["cv_accuracy"],
            "reference_accuracy": reference,
            "exceeds_reference": hit / (len(y) - split) > reference if reference else None,
        }
    fields = list(assignments[0])
    write_csv("spin_75_25_split.csv", assignments, fields)
    write_csv("spin_75_25_predictions.csv", predictions, [*fields, "predicted_spin", "correct"])
    write_json("spin_75_25_models.json", models)
    write_json("spin_75_25_metrics.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

