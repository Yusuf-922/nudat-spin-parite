"""Evaluate Wen's CART setup on the same four outer NuDat folds."""
import json
import sys

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
sys.path.insert(0, str(ROOT / "deps"))
from sklearn.tree import DecisionTreeClassifier

def main():
    split = read("spin_nested_75_split")
    improved = {r["row_id"]: r for r in read("spin_nested_75_predictions")}
    source = {r["row_id"]: r for r in read("labels")}
    x = np.array([[int(r["z"]), int(r["n"])] for r in split])
    assert len(x) == len(set(map(tuple, x)))
    assert len(split) == len({r["row_id"] for r in split})
    assert all(all(r[key] == source[r["row_id"]][key] for key in
                   ("z", "n", "spin", "category")) for r in split)
    assert all(float(r["level_order"]) == 1 and float(r["level_energy_keV"]) == 0 for r in split)
    assert set(improved) == {r["row_id"] for r in split if r["spin"]}
    assert set(improved) == {r["row_id"] for r in source.values()
                            if r["spin"] and r["category"] in GROUPS}
    results, predictions = {}, []
    folds = np.array([int(r["outer_fold"]) for r in split])
    groups = np.array([r["category"] for r in split])
    y = np.array([int(r["spin"].split("/")[0]) if r["spin"] else -1 for r in split])
    reported = json.loads((ROOT / "spin_nested_75_metrics.json").read_text(encoding="utf-8"))
    for group, (_, reference) in GROUPS.items():
        counts = []
        for fold in range(4):
            eligible = (groups == group) & (y >= 0)
            train = eligible & (folds != fold)
            test = eligible & (folds == fold)
            assert not set(map(tuple, x[train])) & set(map(tuple, x[test]))
            model = DecisionTreeClassifier(criterion="gini", max_depth=11, random_state=193)
            model.fit(x[train], y[train])
            predicted = model.predict(x[test])
            enhanced_hits = 0
            for i, spin in zip(np.flatnonzero(test), predicted):
                row = split[i]
                better = improved[row["row_id"]]
                assert int(better["outer_fold"]) == fold
                assert bool(int(better["correct"])) == (better["predicted_spin"] == row["spin"])
                enhanced_hits += int(better["correct"])
                predictions.append(dict(row, wen_tree_prediction=f"{spin}/2",
                                        wen_tree_correct=int(spin == y[i]),
                                        enhanced_prediction=better["predicted_spin"],
                                        enhanced_correct=better["correct"]))
            counts.append(dict(fold=fold, train=int(train.sum()), test=int(test.sum()),
                               wen_tree_correct=int((predicted == y[test]).sum()),
                               enhanced_correct=enhanced_hits))
        total = sum(row["test"] for row in counts)
        cart = sum(row["wen_tree_correct"] for row in counts)
        enhanced = sum(row["enhanced_correct"] for row in counts)
        assert enhanced == reported[group]["correct"] and total == reported[group]["test_rows"]
        results[group] = dict(test_rows=total, wen_tree_correct=cart, wen_tree_accuracy=cart/total,
                              enhanced_correct=enhanced, enhanced_accuracy=enhanced/total,
                              wen_reported_single_split=reference,
                              wen_reported_repeat_mean={"EO": .671, "OE": .723}[group],
                              folds=counts)
    write_csv("spin_wen_comparison_predictions.csv", predictions, list(predictions[0]))
    (ROOT / "spin_wen_comparison_metrics.json").write_text(json.dumps(results, indent=2)+"\n",
                                                          encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

