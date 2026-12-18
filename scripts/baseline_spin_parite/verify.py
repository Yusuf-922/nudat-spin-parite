"""Cross-check lists and predictions against the shared NuDat split."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def target(row, task):
    if task == "joint":
        return row["spin"] + row["parity"] if row["spin"] and row["parity"] else ""
    return row[task]

def audit(task, rows, prediction_field):
    eligible = [row for row in rows if target(row, task)]
    assert read(task + "_list") == eligible
    train = [row for row in eligible if row["split"] == "train"]
    test = {row["row_id"]: row for row in eligible if row["split"] == "test"}
    train_keys = {(row["z"], row["n"]) for row in train}
    test_keys = {(row["z"], row["n"]) for row in test.values()}
    assert train_keys.isdisjoint(test_keys)
    predictions = read(task + "_predictions")
    assert len(predictions) == len(test)
    assert {row["row_id"] for row in predictions} == set(test)
    majority = Counter(target(row, task) for row in train).most_common(1)[0][0]
    observed = defaultdict(Counter)
    correct = spin_correct = parity_correct = baseline = 0
    seen = {}
    for row in predictions:
        actual = test[row["row_id"]]
        key = actual["z"], actual["n"]
        predicted = row[prediction_field]
        assert seen.setdefault(key, predicted) == predicted
        truth = target(actual, task)
        observed[key][truth] += 1
        correct += predicted == truth
        baseline += majority == truth
        if task == "joint":
            spin_correct += predicted[:-1] == actual["spin"]
            parity_correct += predicted[-1] == actual["parity"]
    print(task, "train", len(train), "test", len(test), "correct", correct,
          "majority", baseline, "joint spin/parity", spin_correct, parity_correct,
          "within-nuclide conflicts", sum(len(counts) > 1 for counts in observed.values()))

if __name__ == "__main__":
    rows = read("labels")
    for task in ("joint", "parity", "spin"):
        audit(task, rows, "prediction" if task == "joint" else f"predicted_{task}")

