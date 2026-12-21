"""Fresh ServeGen rollouts and matched validation for constrained PPO."""

import json
from types import SimpleNamespace

import servegen_v24 as prev

ROOT = prev.ROOT.with_name("servegen_v25")
STEPS = 4
pin = prev.pin
write = prev.old.exp.cal.write


def grid(step, workers=4):
    if step < 0:
        return prev.grid(-1, workers)
    root = ROOT / f"round{step}"
    a = SimpleNamespace(root=root, source=prev.old.exp.cal.ROOT, workers=workers)
    data = prev.old.cases(2000 + step, clients=(53, 129, 31, 58))
    for w in data.values():
        rows = w["rows"]
        for i in range(32, 56):
            rows[i]["arrival_s"] = rows[32 + (i - 32) // 8 * 8]["arrival_s"]
    pin(root / "inputs.json", data)
    return a, data


def run(step, models, workers=4):
    a, data = grid(step, workers)
    for name, model in models.items():
        if model:
            pin(a.root / name / "actor.json", model)
    prev.old.launch(
        a,
        [(c, dict(w, explore=step >= 0), m) for c, w in data.items() for m in models],
        prev.stream,
        min_updates=2,
    )
    return a, data


def initial():
    model = json.loads((prev.ROOT / "round7/updated.json").read_text())
    model["prefill"]["budget"] = 8192
    model["prefill"]["residual"] = [0.22, -0.1, 0.5]
    model["decode"]["residual"] = [1.0, -0.1, 0.0]
    return model


if __name__ == "__main__":
    for step in range(STEPS):
        run(step, {"UB": None})
