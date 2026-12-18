"""Audit fixed-test errors by odd-nucleon coverage in training."""
import csv
import json
import math

from spin_model import ROOT, write_csv
from spin_weak import candidates

MODELS = ("spin_weak", "spin_weak_classifiers", "spin_diffusion")
GROUPS = {"EO": ("n", .716), "OE": ("z", .793)}

def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def main():
    rows = read("labels")
    train = [r for r in rows if r["split"] == "train"]
    expected = {r["row_id"]: r for r in rows if r["split"] == "test"
                and r["category"] in GROUPS and r["spin"]}
    assert not {(r["z"], r["n"]) for r in train} & {
        (r["z"], r["n"]) for r in expected.values()
    }
    report = []
    for model in MODELS:
        predictions = read(model + "_predictions")
        metrics = json.loads((ROOT / f"{model}_metrics.json").read_text(encoding="utf-8"))
        assert len(predictions) == len(expected)
        assert {r["row_id"] for r in predictions} == set(expected)
        for group, (axis, threshold) in GROUPS.items():
            group_train = [r for r in train if r["category"] == group]
            certain = {r[axis] for r in group_train if r["spin"]}
            tentative = {r[axis] for r in group_train if candidates(r)}
            buckets = {key: [] for key in ("confirmed", "tentative_only", "unseen")}
            for pred in predictions:
                actual = expected[pred["row_id"]]
                if actual["category"] != group:
                    continue
                number = actual[axis]
                coverage = ("confirmed" if number in certain else
                            "tentative_only" if number in tentative else "unseen")
                buckets[coverage].append(pred["predicted_spin"] == actual["spin"])
            size = sum(len(items) for items in buckets.values())
            hits = sum(sum(items) for items in buckets.values())
            assert hits == metrics[group]["correct"] and size == metrics[group]["test_rows"]
            minimum = math.floor(threshold * size) + 1
            for key, outcomes in buckets.items():
                report.append(dict(model=model, category=group, odd_coordinate=axis,
                                   coverage=key, test_rows=len(outcomes), correct=sum(outcomes),
                                   accuracy=sum(outcomes) / len(outcomes) if outcomes else "",
                                   total_test=size, total_correct=hits, threshold=threshold,
                                   required_correct=minimum, additional_correct=minimum-hits))
    write_csv("spin_error_coverage.csv", report, list(report[0]))
    for item in report:
        print(item["model"], item["category"], item["coverage"],
              item["correct"], item["test_rows"], item["additional_correct"])

if __name__ == "__main__":
    main()
