"""Greedy paired ablations and fixed final checkpoint evaluation."""

import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import servegen_v25 as sim


def controls():
    start = sim.initial()
    budget = deepcopy(start)
    for role in sim.prev.ROLES:
        budget[role]["residual"] = [0.0, 0.0, 0.0]
    fifo = deepcopy(budget)
    fifo["prefill"]["head.weight"][0] = [0.0] * 16
    fifo["prefill"]["residual"] = [0.0, -1.0, 0.0]
    shortest = deepcopy(fifo)
    shortest["prefill"]["residual"] = [0.0, 0.0, 1.0]
    return {
        "v25_fifo": fifo,
        "v25_short": shortest,
        "v25_budget": budget,
        "v25_init": start,
    }


def final():
    return json.loads((sim.ROOT / f"round{sim.STEPS - 1}" / "updated.json").read_text())


def validate():
    models = {**controls(), "v25": final()}
    a, data = sim.run(-1, models, 6)
    rows = [
        r
        for m in ("UB", "joint", *models)
        for r, *_ in sim.prev.episodes(a, data, m, False)
        if r["window"]
    ]
    sim.write(sim.ROOT / "validation.csv", rows)


def external():
    import external_servegen_v20 as harness

    model = final()
    folder = sim.ROOT / "external_test"
    sim.pin(folder / "actor.json", model)
    harness.run(
        harness.ref.train.options(),
        SimpleNamespace(root=folder, load=lambda: model),
        "V25",
        "renew",
    )


if __name__ == "__main__":
    if "--workers" in sys.argv:
        external()
    elif "--controls" in sys.argv:
        sim.run(-1, controls(), 6)
    else:
        validate()
