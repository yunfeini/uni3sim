"""Collect decision-time sets for matched ServeGen counterfactuals."""

import argparse
import json
from pathlib import Path

import eval_servegen_actor as v7
import servegen_actor as study
import servegen_calibration as cal
import servegen_credit as credit
import servegen_heads as heads
import train_servegen_v8 as train

ROOT = study.ROOT.with_name("servegen_v8")


def teacher(root, source, previous, v7_dir, workers):
    v7.check_lock(v7_dir, source, previous)

    def builder(ds, scenario, name, index):
        cfg = study.config(source, previous, scenario)
        cfg["phase_gate"]["batch_actor"]["items"] = True
        return cfg

    runs = heads.run_grid(
        root, source, "teacher_base", "teacher", ["base"], builder, workers
    )
    traces = {
        (ds, role): (group["base"]["reward"], pool["trajectory"])
        for (ds, sc, q, l), group in runs.items()
        for role, pool in group["base"]["pools"].items()
    }
    rows = json.loads((v7_dir / "teacher_map.json").read_text())
    for r in rows:
        reward, trace = traces[r["dataset"], r["role"]]
        state = trace[r["index"]]
        if reward != r["reward"] or state != {**r["state"], "items": state["items"]}:
            raise ValueError("teacher replay mismatch")
        r["state"] = state
    cal.pin(root / "teacher_map.json", rows)
    print("verified", len(rows), "paired events")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--previous", type=Path, default=heads.ROOT)
    p.add_argument("--v7", type=Path, default=study.ROOT)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    return (
        a.root.resolve(),
        a.source.resolve(),
        a.previous.resolve(),
        a.v7.resolve(),
        a.workers,
    )


def checked_event(orig, alt, i, role):
    event = credit.contribution(orig, alt, i, role)
    a = event["state"]
    b = alt["pools"][role]["trajectory"][i]
    if {
        **a,
        "action": 1 - a["action"],
        "logp": None,
        "dispatch": b["dispatch"],
    } != b:
        raise ValueError("actor state mismatch")
    for other in orig["pools"].keys() - {role}:
        pre = [
            [e for e in run["pools"][other]["trajectory"] if e["t"] < a["t"]]
            for run in (orig, alt)
        ]
        if pre[0] != pre[1]:
            raise ValueError("other pool drift")
    return event


def online(root, source, previous, v7_dir, workers):
    train.lock(root, previous, v7_dir)
    data = train.windows(root, "online")
    plan = {}

    def builder(ds, scenario, name, index):
        flip = None if name == "base" else plan.get((ds, scenario, name))
        if name != "base" and flip is None:
            return None
        return train.config(
            root, source, previous, scenario, "sets", seed=18800 + index, flip=flip
        )

    base = heads.run_grid(
        root, source, "online_base", "online", ["base"], builder, workers, windows=data
    )
    for (ds, scenario, _, _), g in base.items():
        for role, pool in g["base"]["pools"].items():
            for i in (0, 2, 4):
                if i < len(pool["trajectory"]):
                    plan[ds, scenario, f"{role}_{i}"] = (role, i)
    names = sorted({k[2] for k in plan})
    branches = heads.run_grid(
        root, source, "online_flips", "online", names, builder, workers, windows=data
    )
    result = []
    for ctx, group in sorted(branches.items()):
        ds, sc, _, level = ctx
        orig = base[ctx]["base"]
        for name, alt in sorted(group.items()):
            role, i = plan[ds, sc, name]
            event = checked_event(orig, alt, i, role)
            result.append({"dataset": ds, "load": level, "role": role, **event})
    if len(result) != len(plan):
        raise ValueError("missing paired action")
    cal.pin(root / "online_map.json", result)
    train.train(root, source, previous, v7_dir, online=True)


if __name__ == "__main__":
    args = options()
    teacher(*args)
    train.train(*args[:4])
    online(*args)
