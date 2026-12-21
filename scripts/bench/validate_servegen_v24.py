"""Repeat identical ServeGen cases and freeze the final step for trace tests."""

import json
from types import SimpleNamespace

import servegen_v24 as sim


def checkpoint(step):
    return json.loads((sim.ROOT / f"round{step - 1}" / "updated.json").read_text())


def validate():
    init = sim.initial()
    last = checkpoint(sim.STEPS)
    models = {
        "prior": init,
        "middle": checkpoint(sim.STEPS // 2),
        "P_update": dict(init, prefill=last["prefill"]),
        "D_update": dict(init, decode=last["decode"]),
        "joint": last,
    }
    a, data = sim.run(-1, {"UB": None, **models}, 6)
    rows = [
        row
        for m in ("UB", *models)
        for row, *_ in sim.episodes(a, data, m, False)
        if row["window"]
    ]
    sim.old.exp.cal.write(a.root / "cells.csv", rows)


def external():
    import external_servegen_v20 as harness

    model = checkpoint(sim.STEPS)
    folder = sim.ROOT / "validation" / "joint"
    sim.pin(folder / "actor.json", model)
    harness.run(
        harness.ref.train.options(),
        SimpleNamespace(root=folder, load=lambda: model),
        "V24",
        "renew",
    )


if __name__ == "__main__":
    import sys

    if "--workers" in sys.argv:
        external()
    else:
        validate()
