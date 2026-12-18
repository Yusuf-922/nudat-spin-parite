"""Screen bracketing-chain corrections to adaptive spin votes."""
import argparse
import numpy as np

from spin_adaptive import SHAPES, votes
from spin_error_coverage import GROUPS, read
from spin_model import write_csv
from spin_transfer import coordinates
from spin_valence_screen import PARAMS

RULES = [(0, 0.)] + [(gap, weight) for gap in (4, 8, 14, 24) for weight in (.25, .5, 1.)]

def bracket(x, groups, labels, query, target):
    delta = query[:, None] - x
    same = (delta[:, :, 0] == 0) & (groups == target)
    d = delta[:, :, 1]
    before = np.where(same & (d > 0), d, np.inf)
    after = np.where(same & (d < 0), -d, np.inf)
    left = before.argmin(axis=1)
    right = after.argmin(axis=1)
    agrees = labels[left] == labels[right]
    span = np.where(agrees, before.min(axis=1) + after.min(axis=1), np.inf)
    return span, labels[left]

def evaluate(x, g, y, train, test, target, seed):
    classes, code = np.unique(y[train], return_inverse=True)
    onehot = np.eye(len(classes))[code]
    own = np.flatnonzero(g[train] == target)
    oof = np.empty((len(PARAMS)*len(SHAPES), len(own), len(classes)))
    gaps = np.empty(len(own))
    choices = np.empty(len(own), dtype=int)
    order = np.random.default_rng(seed).permutation(len(own))
    for fold in np.array_split(order, 5):
        valid = own[fold]
        fit = ~np.isin(np.arange(len(train)), valid)
        x_fit, g_fit, query = x[train[fit]], g[train[fit]], x[train[valid]]
        oof[:, fold] = list(votes(x_fit, g_fit, onehot[fit], query, target, PARAMS, True))
        gaps[fold], choices[fold] = bracket(x_fit, g_fit, code[fit], query, target)
    truth = code[own]
    base = (oof.argmax(axis=2) == truth).sum(axis=1)
    best_hits, best_model, best_rule = int(base.max()), int(base.argmax()), 0
    base_hits = best_hits
    for rule, (limit, weight) in enumerate(RULES[1:], 1):
        mask = gaps <= limit
        if not mask.any():
            continue
        mixed = (1-weight)*oof[:, mask] + weight*np.eye(len(classes))[choices[mask]]
        correction = ((mixed.argmax(axis=2)==truth[mask]).sum(axis=1) -
                      (oof[:,mask].argmax(axis=2)==truth[mask]).sum(axis=1))
        hits = base + correction
        if hits.max() > best_hits:
            best_model, best_hits, best_rule = int(hits.argmax()), int(hits.max()), rule
    limit, weight = RULES[best_rule]
    record = dict(cv=best_hits/len(own), adaptive_cv=base_hits/len(own),
                  gain=(best_hits-base_hits)/len(own), bracket_limit=limit, bracket_weight=weight)
    if not len(test):
        return record, None
    index, shape = divmod(best_model, len(SHAPES))
    result = next(p for i,p in enumerate(votes(
        x[train],g[train],onehot,x[test],target,[PARAMS[index]],True)) if i==shape)
    gap, choice = bracket(x[train],g[train],code,x[test],target)
    mask = gap<=limit
    result[mask] = (1-weight)*result[mask]+weight*np.eye(len(classes))[choice[mask]]
    return record, classes[result.argmax(axis=1)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    test_mode = parser.parse_args().test
    rows = [r for r in read("labels") if r["category"] in GROUPS and r["spin"]]
    index = {r["row_id"]:i for i,r in enumerate(rows)}
    assert len(index) == len(rows) == len({(r["z"], r["n"]) for r in rows})
    x, y = coordinates(rows), np.array([r["spin"] for r in rows])
    g = np.array([r["category"] for r in rows])
    splits = read("spin_repeat_10_splits")
    summary, predictions = [], []
    for repeat in range(1, 11 if test_mode else 4):
        parts = {r["row_id"]:r["partition"] for r in splits if r["repeat"]==str(repeat)
                 and r["tentative"]=="0"}
        assert set(parts) == set(index)
        train = np.array([i for key,i in index.items() if parts[key]=="train"])
        for target in GROUPS if test_mode else ("EO",):
            query = np.array([i for key,i in index.items() if test_mode and
                              parts[key]=="holdout" and g[i]==target],dtype=int)
            assert not np.intersect1d(train,query).size
            record, labels = evaluate(x,g,y,train,query,target,86100+repeat)
            if test_mode:
                correct = int((labels==y[query]).sum())
                record.update(correct=correct,test_rows=len(query),accuracy=correct/len(query))
                predictions.extend(dict(repeat=repeat,category=target,row_id=rows[i]["row_id"],
                                        actual_spin=y[i],predicted_spin=p) for i,p in zip(query,labels))
            record.update(repeat=repeat,category=target)
            summary.append(record)
            print(record,flush=True)
    write_csv("spin_bracket_10_scores.csv" if test_mode else "spin_bracket_screen.csv",
              summary,list(summary[0]))
    if test_mode:
        write_csv("spin_bracket_10_predictions.csv",predictions,list(predictions[0]))

if __name__ == "__main__":
    main()
