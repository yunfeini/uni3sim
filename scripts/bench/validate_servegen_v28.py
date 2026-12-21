"""Frozen fourth-round policies on held-out synthetic panels and warmed tests."""

import json
import sys
from types import SimpleNamespace

import external_servegen_v27 as external
import servegen_v28 as study
import validate_servegen_v26 as prior

root = study.root
sim = study.prev


def load(name):
    return json.loads((root / (name + ".json")).read_text())


def run(split):
    model = load("final")
    if split in ("old", "fresh"):
        a = external.ref.train.options()
        if split == "fresh":
            external.compare(a, "V28", model, output=root / "fresh")
        else:
            folder = root / "old"
            sim.pin(folder / "actor.json", model)
            external.harness.run(
                a, SimpleNamespace(root=folder, load=lambda: model), "V28", "renew"
            )
        return
    models = {"v28": model, "v28_free": load("v28_free_3"), "v28_bc": load("teacher")}
    if split == "validation":
        a, data = sim.prev.grid(-1, workers=9)
        sim.launch(a, data, models)
    elif split == "stress":
        a, data = prior.stress(models)
    else:
        raise ValueError(split)
    rows = []
    for m in ("UB", "v25", "v27", *models):
        for row, _, _, ev in sim.sim.episodes(a, data, m, False):
            if m in models:
                prior.audit_history(ev)
            if row["window"]:
                rows.append(row)
    sim.write(root / (split + ".csv"), rows)


if __name__ == "__main__":
    run(sys.argv.pop(1))
