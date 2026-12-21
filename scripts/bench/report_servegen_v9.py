"""Pool only matched contrasts and keep the V9 held-out clients separate."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from plot_servegen_v7 import plot
from report_phase_study import METRICS, contrasts
from servegen_calibration import write

PAIRS = (("risk", "updated"), ("risk", "split_ppo"))
ABLATIONS = (
    ("budget", "updated"),
    ("stratified", "budget"),
    ("admission", "stratified"),
    ("risk", "admission"),
)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root):
    effects, usage, direct = [], [], []
    for q, stages in [
        (1, ("q1", "fresh", "new_q1")),
        (2, ("q2", "fresh_q2", "new_q2")),
    ]:
        pooled = []
        clients = set()
        pairs = PAIRS + ABLATIONS if q == 1 else PAIRS
        methods = {m for pair in pairs for m in pair}
        for stage in stages:
            rows = read(root / f"{stage}_comparison.csv")
            current = {int(r["dataset"].split("_")[2]) for r in rows}
            if len(current) != 6 or current & clients:
                raise ValueError("overlap or missing evaluation clients")
            clients.update(current)
            expected = {
                (c, l, s, m)
                for c in current
                for l in ("low", "high")
                for s in ("pd_disagg", "colocated")
                for m in methods
            }
            keys = set()
            for row in rows:
                keys.add(
                    (
                        int(row["dataset"].split("_")[2]),
                        row["load"],
                        row["scenario"],
                        row["policy"],
                    )
                )
                if int(row["queues"]) != q:
                    raise ValueError("wrong queues")
                for name in ("reward", *METRICS):
                    row[name] = float(row[name]) if row[name] else None
            if keys != expected or len(keys) != len(rows):
                raise ValueError("unmatched evaluation")
            pooled.extend(rows)
            comparisons = [("risk", "updated"), ("risk", "split_ppo")]
            if q == 1:
                comparisons.extend(
                    (m, b)
                    for m in ("budget", "stratified", "admission")
                    for b in ("updated", "split_ppo")
                )
            direct.extend({"stage": stage, **r} for r in contrasts(rows, comparisons))
            events = read(root / f"{stage}_events.csv")
            for m in sorted(methods - {"split_ppo"}):
                for role in ("prefill", "decode", "colocated"):
                    samples = [
                        r for r in events if r["role"] == role and r["policy"] == m
                    ]
                    accepted = [r for r in samples if int(r["override"])]
                    same = sum(not int(r["changes_admission"]) for r in accepted)
                    if role != "prefill" and m in ("risk", "admission") and same:
                        raise ValueError("unexpected order-only override")
                    usage.append(
                        {
                            "stage": stage,
                            "policy": m,
                            "role": role,
                            "events": len(samples),
                            "overrides": len(accepted),
                            "order_only": same,
                        }
                    )
            print(
                stage,
                Counter(r["trajectory_source"] for r in rows if r["policy"] == "risk"),
            )
        effects.extend({"queues": q, **r} for r in contrasts(pooled, pairs))
    write(root / "pooled.csv", effects)
    write(root / "usage.csv", usage)
    write(root / "direct.csv", direct)


def chart(root, out):
    plot(
        root,
        out,
        heading="新增 ServeGen 客户 · V9 相对 V8 的延迟变化（%）",
        policy="risk",
        reference="updated",
        prefix="new_",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    summarize(args.root)
    chart(args.root, args.out or args.root / "latency.svg")
