"""Evaluate the residual-physics finalists on the first two fixed holdouts."""
import numpy as np

from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_physical_residual import SHAPES, SETTINGS, measurements, residuals, structure, votes
from spin_transfer import coordinates

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    x = coordinates(rows)
    _, filling, _, _ = structure(x)
    geometry = np.column_stack((x / 12, filling / .35))
    raw = measurements(rows)
    groups = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    split = read("spin_repeat_10_splits")
    screen = read("spin_physical_residual_screen")
    reference = {(r["repeat"], r["category"]):r for r in read("spin_adaptive_ensemble_scores")}
    records, predictions = [], []
    for repeat in ("1", "2"):
        parts = {r["row_id"]:r["partition"] for r in split
                 if r["repeat"] == repeat and r["tentative"] == "0"}
        assert set(parts) == set(index)
        train = np.array([i for k,i in index.items() if parts[k] == "train"])
        test = np.array([i for k,i in index.items() if parts[k] == "holdout" and groups[i] == "EO"])
        assert not np.intersect1d(train, test).size and len(test) == 101
        classes, code = np.unique(truth[train], return_inverse=True)
        for width, strength in ((2., 6.), (1., 6.), (2., 2.5)):
            setting, = [r for r in screen if r["repeat"] == repeat and r["category"] == "EO"
                        and r["features"] == "excitation+deformation"
                        and float(r["width"]) == width and float(r["strength"]) == strength]
            normalized = residuals(raw, geometry, groups, train, width)
            diff = abs(normalized[test, None] - normalized[train])
            extra = strength*np.nan_to_num(diff[:,:,2:4],nan=0.).mean(axis=2)
            k, j = divmod(int(setting["setting"]), len(SHAPES))
            choices = votes(x[train],groups[train],np.eye(len(classes))[code],x[test],
                            "EO",[SETTINGS[k]],extra_distance=extra)
            pred = classes[next(p for i,p in enumerate(choices) if i==j)]
            hits = int((pred==truth[test]).sum())
            record = dict(repeat=repeat, category="EO", width=width, strength=strength,
                          correct=hits,total=len(test),baseline_correct=int(reference[repeat,"EO"]["correct"]))
            records.append(record)
            predictions.extend(dict(repeat=repeat,category="EO",width=width,strength=strength,
                                    row_id=rows[i]["row_id"],actual_spin=truth[i],predicted_spin=p)
                               for i,p in zip(test,pred))
            print(record,flush=True)
    write_csv("spin_physical_residual_pilot.csv",records,list(records[0]))
    write_csv("spin_physical_residual_pilot_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()
