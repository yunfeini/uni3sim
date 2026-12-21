"""ServeGen-only paired rollouts for the three independent batch actors."""

import argparse
from pathlib import Path

import numpy as np
import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
import servegen_data as sg
import servegen_heads as heads
from phase_gate import ROLES

ROOT = heads.ROOT.with_name("servegen_v7")


METHODS = ("pair_only", "teacher_actor", "online_actor")


def lock(root, previous, stage, create=False):
    if stage not in ("teacher", "online"):
        raise ValueError("invalid training split")
    files = ["teacher_map.json", "teacher_plan.json"]
    methods = METHODS[:2]
    if stage == "online":
        files += ["online_map.json", "online_plan.json", "teacher_frozen.json"]
        methods = METHODS
    files += [m + "/" + r + ".npz" for m in methods for r in ROLES]
    f = root / (stage + "_frozen.json")
    if not create and not f.is_file():
        raise ValueError("missing frozen actor")
    cal.pin(
        f,
        {
            "v6": sg.sha(previous / "heads_frozen.json"),
            "artifacts": {n: sg.sha(root / n) for n in files},
        },
    )


def config(
    source, previous, scenario, model=None, *, seed=None, flip=None, fixed_d=False
):
    # V6 split BC provides the deterministic teacher continuation. D uses
    # the existing short-remaining rule until it has its own learned policy.
    legacy = heads.path(previous, "split_bc", scenario) if model is None else None
    spec = heads.gate(source, scenario, True, legacy)
    batch = {}
    if model is not None:
        for role in ROLES[:2] if scenario == sim.PD else ROLES[2:]:
            if role == "decode" and fixed_d:
                continue
            file = model / (role + ".npz")
            batch[role] = {"path": str(file.resolve()), "sha256": sg.sha(file)}
    if seed is not None:
        batch["seed"] = seed
    if flip is not None:
        batch["flip"] = list(flip)
    spec["phase_gate"]["batch_actor"] = batch
    return spec


def indices(n, split="teacher"):
    if split == "online":
        # Reachability depends on the prefix only. Never use the eventual
        # number of decisions to pick a sampled action for the gradient.
        return [i for i in (0, 1, 3, 6, 10) if i < n]
    # Include the end of the queue, where tail latency can dominate.
    return sorted(set(np.linspace(0, n - 1, min(4, n)).round().astype(int).tolist()))


def sample(root, source, previous, split, workers):
    if split not in ("teacher", "online"):
        raise ValueError("training splits only")
    heads.freeze(previous, source)
    if split == "online":
        lock(root, previous, "teacher")
    model = root / "teacher_actor" if split == "online" else None
    plan = {}

    def builder(ds, scenario, name, index):
        flip = None
        if name != "base":
            flip = plan.get((ds, scenario, name))
            if flip is None:
                return None
        seed = 9700 + index if split == "online" else None
        return config(source, previous, scenario, model, seed=seed, flip=flip)

    bases = heads.run_grid(
        root, source, split + "_base", split, ["base"], builder, workers
    )
    for (ds, scenario, _, _), group in sorted(bases.items()):
        for role, pool in group["base"]["pools"].items():
            for i in indices(len(pool["trajectory"]), split):
                plan[ds, scenario, f"{role}_{i}"] = (role, i)
    cal.pin(root / (split + "_plan.json"), [list(k) for k in sorted(plan)])
    variants = sorted({k[2] for k in plan})
    branches = heads.run_grid(
        root, source, split + "_flips", split, variants, builder, workers
    )
    events = []
    for ctx, runs in sorted(branches.items()):
        ds, scenario, _, load = ctx
        base = bases[ctx]["base"]
        for name, alt in sorted(runs.items()):
            role, i = plan[ds, scenario, name]
            e = credit.contribution(base, alt, i, role)
            left = e["state"]
            right = alt["pools"][role]["trajectory"][i]
            if {
                k: v for k, v in left.items() if k not in ("action", "logp", "dispatch")
            } != {
                k: v
                for k, v in right.items()
                if k not in ("action", "logp", "dispatch")
            }:
                raise ValueError("changed pre-action state")
            for other in base["pools"].keys() - {role}:

                def before(run, pool=other, now=left["t"]):
                    return [s for s in run["pools"][pool]["trajectory"] if s["t"] < now]

                if before(base) != before(alt):
                    raise ValueError("earlier other-pool decisions changed")
            events.append({"dataset": ds, "load": load, "role": role, **e})
    if len(events) != len(plan):
        raise ValueError("missing intervention")
    cal.pin(root / (split + "_map.json"), events)
    heads.freeze(previous, source)
    print(
        split,
        len(events),
        "pairs",
        sum(abs(r["delta_shortest"]) > 1e-8 for r in events),
        "non-ties",
    )
    return events


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--previous", type=Path, default=heads.ROOT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("split", choices=("teacher", "online"))
    a = p.parse_args()
    return (
        a.root.resolve(),
        a.source.resolve(),
        a.previous.resolve(),
        a.split,
        a.workers,
    )


if __name__ == "__main__":
    sample(*arguments())
