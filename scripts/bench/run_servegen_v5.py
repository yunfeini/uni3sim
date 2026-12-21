"""Native ServeGen-only counterfactual and deployment grids."""

import argparse
from pathlib import Path

import run_servegen as run
import servegen_calibration as cal
import servegen_data as sg

FLIPS = (-1, 1, 3)
PD, CO = run.ROLES
MODELS = ("event_bc", "paired_bc", "paired_ppo")
FROZEN = (
    "prior.json",
    "selection.json",
    "teacher_data.json",
    "online_data.json",
    "teacher_map.json",
    "online_events.json",
    *(m + ".npz" for m in MODELS),
)


def lock(root, create=False):
    if not create and not (root / "frozen.json").is_file():
        raise ValueError("freeze training before validation")
    cal.pin(
        root / "frozen.json",
        {
            "artifacts": {p: sg.sha(root / p) for p in FROZEN},
            "manifest": sg.sha(cal.MANIFEST),
            "loads": cal.LOADS,
            "flips": FLIPS,
        },
    )


def methods(stage):
    if stage in ("teacher", "online", "interventions"):
        return {f"d{d}_{i}": (d, i) for d in (0, 1) for i in FLIPS}
    if stage == "evaluation":
        return {m: (1, -1) for m in ("frozen", "local", *MODELS)}
    raise ValueError("unexpected stage")


def grid(windows, stage):
    for ds, block in cal.blocks(windows).items():
        for role in (PD, CO):
            if stage == "interventions" and role == CO:
                continue
            yield ds, role, 1, block["load"], 0


def policy(root, stage, scenario, name, ds, index, kernel):
    d, flip = methods(stage)[name]
    seed = None
    actor = None
    if stage != "evaluation" and d and scenario == CO:
        return None
    if stage == "online":
        actor = root / "paired_bc.npz"
        seed = 7300 + 3 * index + (2 if scenario == CO else d)
    if name in MODELS:
        actor = root / (name + ".npz")
    if name in ("local", "frozen"):
        cfg = run.phase.config("phase", root / "prior.json")
    else:
        cfg = run.spec(root / "prior.json", scenario, d, actor, flip, seed)
    gate = cfg["phase_gate"]
    gate["audit_forecasts"] = True
    gate["freeze_estimator"] = name == "frozen" or kernel is None
    if not gate["freeze_estimator"]:
        gate["local_residual"] = kernel
    return cfg


def simulate(root, stage, workers):
    held = stage in ("evaluation", "interventions")
    if held:
        lock(root)
    kernel = cal.selection(root)["kernel"]
    windows = cal.prepare(root, "validation" if held else stage)
    blocks = cal.blocks(windows)

    def provider(ds, level, start):
        b = blocks[ds]
        return b["rows"], 1.0, root / "prior.json", b["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        return policy(root, stage, scenario, name, ds, list(blocks).index(ds), kernel)

    run.phase.run_stage(
        root,
        stage,
        methods(stage),
        workers,
        contexts=list(grid(windows, stage)),
        configure=configure,
        data_provider=provider,
    )
    if held:
        lock(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("teacher", "online", "interventions", "evaluation")
    )
    p.add_argument("--root", type=Path, default=cal.ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    simulate(args.root.resolve(), args.stage, args.workers)
