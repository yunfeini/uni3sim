"""Historical rolling validation of conditional output distributions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from audit_phase_predictions import ResidualEstimator, concordance
from phase_gate import crps
import cross_study as cross

FOLDS = (272, 312, 352)
CUTOFF = 392
SIZES = (48, 144, 256)


def prior(rows, end, size):
    if not size <= end <= len(rows):
        raise ValueError("invalid history")
    return [[r["input_tokens"], r["output_tokens"]] for r in rows[end-size:end]]


def score(history, block, a):
    model = ResidualEstimator(history)
    estimates, targets, scores = [], [], []
    for r in block:
        y = r["output_tokens"] - a
        if y <= 0:
            continue
        vals, mass = model.distribution(r["input_tokens"], a)
        scores.append(crps(vals, mass, y))
        estimates.append(model.predict(r["input_tokens"], a)[0])
        targets.append(y)
    if not targets:
        raise ValueError("no surviving outputs")
    return dict(n=len(targets), crps=float(np.mean(scores)),
                mae=float(np.abs(np.subtract(estimates, targets)).mean()),
                predicted=float(np.mean(estimates)), actual=float(np.mean(targets)),
                concordance=concordance(estimates, targets))


def fit(rows):
    if len(rows) != CUTOFF:
        raise ValueError("fit only on the archived prefix")
    results = {}
    for size in SIZES:
        scores = [score(prior(rows, t, size), rows[t:t+cross.study.BLOCK], 1)
                  for t in FOLDS]
        results[size] = np.average([s["crps"] for s in scores], weights=[s["n"] for s in scores])
    best = min(results, key=results.get)
    return best, results, prior(rows, CUTOFF, best)


def main():
    from servegen_data import require_training_source
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=cross.ROOT)
    root = p.parse_args().root
    root.mkdir(parents=True, exist_ok=True)
    audit, choices = [], {}
    for ds in cross.study.SOURCES:
        require_training_source(ds)
        rows, _ = cross.study.sources(ds)
        size, cv, history = fit(rows[:CUTOFF])
        choices[ds] = dict(size=size, cv=cv)
        (root / (ds + "_prior.json")).write_text(json.dumps(history))
        for t in (cross.TEST, 464, 512, cross.REPLICATION):
            for name, past in (("frozen", prior(rows, 144, 144)),
                               ("recent", prior(rows, CUTOFF, 144)), ("calibrated", history)):
                for a in (0, 1):
                    audit.append(dict(dataset=ds, start=t, attained=a, method=name,
                                      **score(past, rows[t:t+cross.study.BLOCK], a)))
    (root / "calibration.json").write_text(json.dumps(choices, indent=2))
    print(choices)
    with (root / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit[0])
        w.writeheader()
        w.writerows(audit)


if __name__ == "__main__":
    main()
