"""Replay ten confirmed-only models and check tentative NuDat spin candidates."""
import json

import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import ROOT, write_csv
from spin_nested_75 import forest, neighborhood
from spin_transfer import coordinates
from spin_weak import candidates
from spin_weak_classifiers import features

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and candidates(r)]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    x = coordinates(rows)
    groups = np.array([r["category"] for r in rows])
    weak = np.array([not r["spin"] for r in rows])
    matrices = {mode: features(x, groups, mode) for mode in ("raw", "shell")}
    splits = read("spin_repeat_10_splits")
    previous = {(int(r["repeat"]), r["row_id"]): r["confirmed_prediction"]
                for r in read("spin_repeat_10_predictions")}
    configs = json.loads((ROOT / "spin_repeat_10_settings.json").read_text(encoding="utf-8"))
    predictions, summary = [], []
    reproduced = 0
    for repeat in range(1, 11):
        split = {r["row_id"]: r for r in splits if int(r["repeat"]) == repeat}
        assert set(split) == set(index)
        train = np.array([i for row_id, i in index.items()
                          if not weak[i] and split[row_id]["partition"] == "train"])
        classes = np.array(sorted({rows[i]["spin"] for i in train}))
        soft = np.zeros((len(rows), len(classes)))
        soft[train, np.searchsorted(classes, [rows[i]["spin"] for i in train])] = 1
        assert not weak[train].any()
        for group in GROUPS:
            config, = [c for c in configs if c["repeat"] == repeat
                       and c["category"] == group and c["training"] == "confirmed"]
            cross = groups != group
            fixed_test = [i for row_id, i in index.items()
                          if (repeat, row_id) in previous and not cross[i]]
            tentative = np.flatnonzero(weak & ~cross)
            query = np.r_[fixed_test, tentative]
            assert not np.intersect1d(query, train).size
            weight = config["forest_weight"]
            probabilities = (1-weight)*neighborhood(x[train], x[query], cross[train],
                                                       soft[train], weak[train], config["kernel"])
            if weight:
                probabilities += weight*forest(matrices[config["forest"][0]], soft, weak, cross,
                                                train, query, config["forest"])
            guesses = classes[probabilities.argmax(axis=1)]
            for i, guess in zip(fixed_test, guesses):
                assert guess == previous[repeat, rows[i]["row_id"]]
                reproduced += 1
            matches = []
            for i, guess in zip(tentative, guesses[len(fixed_test):]):
                row = rows[i]
                allowed = candidates(row)
                matches.append(dict(repeat=repeat, row_id=row["row_id"], name=row["name"],
                                    category=group, z=row["z"], n=row["n"],
                                    nudat_notation=row["spinParity"], spin_candidates=" | ".join(allowed),
                                    predicted_spin=guess, in_candidates=int(guess in allowed)))
            predictions.extend(matches)
            count = sum(r["in_candidates"] for r in matches)
            summary.append(dict(repeat=repeat, category=group, matches=count, total=len(matches),
                                agreement=count/len(matches)))
    assert reproduced == len(previous) == 1970
    assert len(predictions) == 5060
    write_csv("spin_repeat_10_candidate_predictions.csv", predictions, list(predictions[0]))
    write_csv("spin_repeat_10_candidate_scores.csv", summary, list(summary[0]))
    for repeat in range(1, 11):
        print(repeat, [(r["matches"], r["total"], round(100*r["agreement"], 2))
                       for r in summary if r["repeat"] == repeat])

if __name__ == "__main__":
    main()
