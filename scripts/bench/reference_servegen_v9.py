"""Fixed reference policies for the client-disjoint V9 evaluation."""

import json
from pathlib import Path

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_data as sg
import servegen_v9 as study
import train_servegen_v8 as prev

MANIFEST = Path(__file__).with_name("servegen_windows_v9.json")
BASE = ("split_ppo", "updated")


def fresh(root):
    entries = json.loads(MANIFEST.read_text())
    clients = {c for group in sg.WINDOWS.values() for _, c, _ in group}
    seeds = set()
    for group in (
        *cal.manifest().values(),
        *json.loads(prev.MANIFEST.read_text()).values(),
        entries,
    ):
        for _, c, _, s in group:
            if c in clients or s in seeds:
                raise ValueError("ServeGen client or seed overlap")
            clients.add(c)
            seeds.add(s)
    data = cal.generate_windows("validation", entries)
    for w in data["windows"].values():
        w["simulate"] = True
    cal.pin(root / "fresh_data.json", data)
    return data["windows"]


def grid(a, stage, windows, q, methods, builder):
    blocks = cal.blocks(windows)
    contexts = [(ds, sc, q, l, 0) for ds, sc, _, l, _ in sim.grid(windows, stage)]

    def provider(ds, level, start):
        b = blocks[ds]
        return b["rows"], 1.0, a.source / "prior.json", b["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        return builder(ds, scenario, name)

    return sim.run.phase.run_stage(
        a.root,
        stage,
        dict.fromkeys(methods),
        a.workers,
        contexts=contexts,
        configure=configure,
        data_provider=provider,
    )


def reference(a):
    study.check(a)
    windows = fresh(a.root)
    for q in (1, 2):
        grid(
            a,
            f"reference_q{q}",
            windows,
            q,
            BASE,
            lambda ds, sc, name: prev.config(a.v8, a.source, a.v6, sc, name),
        )
    study.check(a)


if __name__ == "__main__":
    reference(study.options())
