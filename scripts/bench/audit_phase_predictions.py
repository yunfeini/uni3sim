"""Historical-prior diagnostic, without using any target block output for fitting."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import run_phase_study as study

sys.path.insert(0, str(study.rr.ROOT / "src/serving/schedule/policy"))
from phase_gate import ResidualEstimator


def concordance(predictions, targets):
    # Treat tied predictions as half-correct. Exclude tied actual lengths.
    pairs = [(x-y)*(a-b) for (x, a), (y, b) in combinations(zip(predictions, targets), 2)
             if a != b]
    if not pairs:
        return None
    return float((np.sign(pairs).mean() + 1.) / 2.)


def audit(rows, start, phase):
    prior = [(r["input_tokens"], r["output_tokens"]) for r in rows[:144]]
    if start < len(prior):
        raise ValueError("overlap with calibration")
    model = ResidualEstimator(prior)
    a = int(phase == "decode")
    block = [r for r in rows[start:start + study.BLOCK] if r["output_tokens"] > a]
    x = np.array([r["input_tokens"] for r in block])
    y = np.array([r["output_tokens"] - a for r in block])
    pred = np.array([model.predict(v, a)[0] for v in x])
    marginal = np.mean([v-a for _, v in prior if v > a])
    local = pred.mean() if len(x) else None
    return dict(phase=phase, start=start, samples=len(y), prior_remaining=marginal,
                predicted_remaining=local, observed_remaining=y.mean() if len(y) else None,
                pooled_mae=np.abs(marginal-y).mean() if len(y) else None,
                conditional_mae=np.abs(pred-y).mean() if len(y) else None,
                prompt_concordance=concordance(x, y),
                conditional_concordance=concordance(pred, y))


def main():
    from servegen_data import require_training_source
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    args = parser.parse_args()
    result = []
    for dataset in study.SOURCES:
        require_training_source(dataset)
        rows, _ = study.sources(dataset)
        for start in (*study.TRAIN, study.TEST, study.FOLLOWUP):
            for role in ("colocated", "decode"):
                result.append(dict(dataset=dataset, **audit(rows, start, role)))
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
