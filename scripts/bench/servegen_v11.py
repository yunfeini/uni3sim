"""Paired PD policy menu with two ServeGen draws per client and load."""

import argparse
from pathlib import Path

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_data as sg

ROOT = cal.ROOT.with_name("servegen_v11")
MENU = ("AA", "AS", "SA", "SS", "uniboost")
SPLITS = ("teacher", "validation")
PHASE = sim.run.phase


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.source = a.source.resolve()
    a.root = a.root.resolve()
    return a


def prepare(a):
    sim.lock(a.source)
    entries = cal.manifest()
    result = {}
    for split in SPLITS:
        group = [
            e
            for e in entries[split]
            if split == "teacher" or e[1] in cal.NATIVE_VALIDATION
        ]
        for draw in (0, 1):
            data = cal.generate_windows(
                split, [(m, c, t, s + draw * 1000000) for m, c, t, s in group]
            )
            if draw == 0:
                original = cal.prepare(a.source, split)
                if any(w != original[k] for k, w in data["windows"].items()):
                    raise ValueError("V5 draw mismatch")
            cal.pin(a.root / f"{split}_{draw}.json", data)
            result[split, draw] = data["windows"]
    return result


def cached(split, draw, method):
    if draw == 0:
        if method in ("AA", "AS"):
            return (
                "teacher" if split == "teacher" else "interventions",
                f"d{int(method[1] == 'S')}_-1",
            )
        if split == "validation" and method == "SS":
            return "evaluation", "local"
    return None


def config(a, method):
    if method == "uniboost":
        return PHASE.config(method, None)
    if method not in MENU:
        raise ValueError("unknown menu item")
    cfg = sim.run.spec(a.source / "prior.json", sim.PD, method[1] == "S")
    cfg["phase_gate"].update(
        mode="phase" if method[0] == "S" else "arrival",
        freeze_estimator=False,
        local_residual=cal.selection(a.source)["kernel"],
        audit_forecasts=True,
    )
    return cfg


def run(a):
    windows = prepare(a)
    for draw in (0, 1):
        blocks = {}
        configs = {}
        for split in SPLITS:
            for ds, b in cal.blocks(windows[split, draw]).items():
                sg.require_training_source(ds)
                if ds in blocks:
                    raise ValueError("overlapping customers")
                blocks[ds] = b
                for m in MENU:
                    if not cached(split, draw, m):
                        configs[ds, m] = config(a, m)

        def provider(ds, level, start, blocks=blocks):
            b = blocks[ds]
            return b["rows"], 1.0, None, b["scale"]

        def configure(name, param, prior, ds, rows, start, scenario, configs=configs):
            return configs.get((ds, name))

        stage = f"draw_{draw}"
        cal.pin(
            a.root / f"{stage}_plan.json",
            {
                "v5": sg.sha(a.source / "frozen.json"),
                "policies": {f"{ds}/{m}": v for (ds, m), v in configs.items()},
            },
        )
        PHASE.run_stage(
            a.root,
            stage,
            dict.fromkeys(MENU),
            a.workers,
            contexts=[(ds, sim.PD, 1, b["load"], 0) for ds, b in blocks.items()],
            configure=configure,
            data_provider=provider,
        )
    sim.lock(a.source)


if __name__ == "__main__":
    run(options())
