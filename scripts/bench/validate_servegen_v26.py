"""Predeclared V26 checkpoint, ablations, fresh long prompts and trace tests."""

import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import servegen_v26 as study

from src.serving.schedule.policy import neural_rank as rank


def final():
    return json.loads((study.ROOT / f"round{study.STEPS - 1}/updated.json").read_text())


def audit_history(ev):
    seen = {r: {} for r in study.sim.ROLES}
    for e in ev:
        counts = seen[e["role"]]
        if e["forced"] or [x[-1] for x in e["x"]] != [
            counts.get(k, 0) for k in e["candidates"]
        ]:
            raise ValueError("invalid candidate history")
        rank.update_skips(counts, e["candidates"], e["selected"])


def stress(models):
    # New random draws from validation only. 29 is unmodified, 11 and 158
    # use progressively larger fractions of prompts sampled from client 29.
    a = SimpleNamespace(
        root=study.ROOT / "stress", source=study.sim.old.exp.cal.ROOT, workers=6
    )
    data = study.sim.old.cases(-26, clients=(11, 158, 29))
    for c, w in data.items():
        rows = w["rows"]
        for i, row in enumerate(rows):
            if c != 29 and i % 4 < (2 if c == 11 else 3):
                row["input_tokens"] = data[29]["rows"][i]["input_tokens"]
            if i >= 32:
                row["arrival_s"] = rows[32 + (i - 32) // 8 * 8]["arrival_s"]
    study.pin(a.root / "inputs.json", data)
    for m, model in models.items():
        if model:
            study.pin(a.root / m / "actor.json", model)
    study.sim.old.launch(
        a,
        [(c, w, m) for c, w in data.items() for m in models],
        study.sim.stream,
        min_updates=2,
    )
    return a, data


def measure(a, data, methods, name):
    rows = []
    for m in methods:
        for row, _, _, ev in study.sim.episodes(a, data, m, False):
            if m.startswith("v26"):
                audit_history(ev)
            if row["window"]:
                rows.append(
                    dict(row, cut=sum(len(e["selected"]) < e["free"] for e in ev))
                )
    study.write(study.ROOT / name, rows)


def validate():
    model = final()
    no_set = deepcopy(model)
    # Keep the same feature width for history replay when disabling the head.
    for r in study.sim.ROLES:
        no_set[r]["attention"] = {**model[r]["attention"], "out": [0.0] * 17}
    no_skip = deepcopy(model)
    for role in study.sim.ROLES:
        att = no_skip[role]["attention"]
        att["out"][-1] = 0.0
        for k in ("q", "k", "v"):
            for vector in att[k]:
                vector[-1] = 0.0
    models = {"v26": model, "v26_no_set": no_set, "v26_no_skip": no_skip}
    a, data = study.run(-1, models, 8)
    measure(a, data, ["UB", "v25", "v25_short", *models], "validation.csv")
    fresh = {"UB": None, "v25": study.start(), "v26": model}
    measure(*stress(fresh), fresh, "stress.csv")


def direct_only():
    model = final()
    for r in study.sim.ROLES:
        weights = model[r]["attention"]["out"]
        weights[:-1] = [0.0] * (len(weights) - 1)
    methods = {"v26_direct": model}
    a, data = study.run(-1, methods, 4)
    measure(a, data, methods, "direct_validation.csv")


def external():
    import external_servegen_v20 as harness

    model = final()
    folder = study.ROOT / "external_test"
    study.pin(folder / "actor.json", model)
    harness.run(
        harness.ref.train.options(),
        SimpleNamespace(root=folder, load=lambda: model),
        "V26",
        "renew",
    )


if __name__ == "__main__":
    if "--workers" in sys.argv:
        external()
    elif "--direct" in sys.argv:
        direct_only()
    elif "--controls" in sys.argv:
        stress({"UB": None, "v25": study.start()})
    else:
        validate()
