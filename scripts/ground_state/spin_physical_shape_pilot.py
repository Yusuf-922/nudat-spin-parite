"""Two locked holdouts for the pre-screened two-neighbor deformation model."""
import numpy as np
from spin_error_coverage import read
from spin_model import write_csv
from spin_physical_shape_screen import EXTRAS, SETTINGS, SHAPES, distances, measurements, votes
from spin_transfer import coordinates

def main():
    rows = [r for r in read("labels") if r["category"] in ("EO","OE") and r["spin"]]
    index = {r["row_id"]: i for i,r in enumerate(rows)}
    x, raw = coordinates(rows), measurements(rows)
    group = np.array([r["category"] for r in rows])
    y = np.array([r["spin"] for r in rows])
    split, screening = read("spin_repeat_10_splits"), read("spin_physical_shape_screen")
    baseline = {(r["repeat"],r["category"]):r for r in read("spin_adaptive_ensemble_scores")}
    output, predictions = [], []
    for repeat in ("1","2"):
        partition = {r["row_id"]:r["partition"] for r in split if r["repeat"]==repeat
                     and r["tentative"]=="0"}
        assert set(partition)==set(index)
        train = np.array([i for k,i in index.items() if partition[k]=="train"])
        test = np.array([i for k,i in index.items() if partition[k]=="holdout" and group[i]=="OE"])
        assert not np.intersect1d(train,test).size
        row, = [r for r in screening if r["repeat"]==repeat and r["category"]=="OE"
                and r["features"]=="deformation_removed+deformation_added" and float(r["strength"])==6.]
        subset, strength = EXTRAS[int(row["extra_id"])]
        setting, shape = divmod(int(row["setting"]),len(SHAPES))
        classes, code = np.unique(y[train],return_inverse=True)
        extra = distances(raw,train,test,subset,strength)
        guess = votes(x[train],group[train],np.eye(len(classes))[code],x[test],
                      "OE",[SETTINGS[setting]],extra_distance=extra)
        pred = classes[next(p for i,p in enumerate(guess) if i==shape)]
        correct = int((pred==y[test]).sum())
        output.append(dict(repeat=repeat,category="OE",correct=correct,total=len(test),
                           baseline_correct=int(baseline[repeat,"OE"]["correct"])))
        predictions.extend(dict(repeat=repeat,category="OE",row_id=rows[i]["row_id"],
                                actual_spin=y[i],predicted_spin=p) for i,p in zip(test,pred))
        print(output[-1])
    write_csv("spin_physical_shape_pilot.csv",output,list(output[0]))
    write_csv("spin_physical_shape_pilot_predictions.csv",predictions,list(predictions[0]))

if __name__=="__main__":
    main()
