"""Run two holdouts for one density-screen finalist in each spin group."""
import numpy as np

from spin_error_coverage import GROUPS, read
from spin_physical_density import FIELDS, SETTINGS, SHAPES, reliability_distance, votes
from spin_physical_screen import measurements
from spin_model import write_csv
from spin_transfer import coordinates

def main():
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    x, raw = coordinates(rows), measurements(rows)
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    group = np.array([r["category"] for r in rows])
    truth = np.array([r["spin"] for r in rows])
    split = read("spin_repeat_10_splits")
    screen = read("spin_physical_density_screen")
    ref = {(r["repeat"],r["category"]):r for r in read("spin_adaptive_ensemble_scores")}
    reports, predictions = [], []
    for repeat in ("1","2"):
        part = {r["row_id"]:r["partition"] for r in split
                if r["repeat"]==repeat and r["tentative"]=="0"}
        assert set(part)==set(index)
        train = np.array([i for k,i in index.items() if part[k]=="train"])
        classes, y = np.unique(truth[train],return_inverse=True)
        for target, names, strength in (("EO","excitation+deformation",3.),
                                        ("OE","separation+excitation",2.)):
            option, = [r for r in screen if r["repeat"]==repeat and r["category"]==target
                       and r["features"]==names and float(r["strength"])==strength]
            test = np.array([i for k,i in index.items() if part[k]=="holdout" and group[i]==target])
            assert not np.intersect1d(train,test).size
            subset = tuple(FIELDS.index(name) for name in names.split("+"))
            extra = reliability_distance(raw,train,test,subset,strength)
            outputs = votes(x[train],group[train],np.eye(len(classes))[y],x[test],
                            target,[SETTINGS[int(option["setting"])]],extra_distance=extra)
            pred = classes[next(p for j,p in enumerate(outputs) if j==int(option["shape"]))]
            correct = int((pred==truth[test]).sum())
            old = ref[repeat,target]
            assert int(old["test_rows"])==len(test)
            report = dict(repeat=repeat,category=target,features=names,strength=strength,
                          correct=correct,total=len(test),baseline_correct=int(old["correct"]))
            reports.append(report)
            predictions.extend(dict(repeat=repeat,category=target,row_id=rows[i]["row_id"],
                                    actual_spin=truth[i],predicted_spin=p) for i,p in zip(test,pred))
            print(report)
    write_csv("spin_physical_density_pilot.csv",reports,list(reports[0]))
    write_csv("spin_physical_density_pilot_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
