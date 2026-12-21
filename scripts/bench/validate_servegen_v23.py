"""Deterministic three-way ablation. The same P policy runs in all arms."""

import argparse
import json

import servegen_v23 as sim


def run(workers, methods):
    a, data = sim.grid(-1, workers)
    jobs = []
    for m in methods:
        if m not in ("bc", "warm", "scratch"):
            raise ValueError("unsupported neural variant")
        source = (
            sim.ROOT
            / ("round0" if m == "bc" else f"round{len(sim.TRAIN) - 1}")
            / ("warm" if m == "bc" else m)
        )
        file = source / ("actor.json" if m == "bc" else "updated.json")
        sim.exp.cal.pin(a.root / m / "actor.json", json.loads(file.read_text()))
        jobs.extend((c, w, m) for c, w in data.items())
    sim.launch(a, jobs, sim.stream, min_updates=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--methods", default="bc,scratch,warm")
    opt = p.parse_args()
    run(opt.workers, opt.methods.split(","))
