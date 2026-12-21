"""Independent ServeGen evaluation. No checkpoint selection."""

import json
import sys
from copy import deepcopy

import servegen_v27 as study
import validate_servegen_v26 as prior


def load(name):
    return json.loads((study.ROOT / (name + ".json")).read_text())


def run(split):
    models = {"v27": load("final")}
    if split == "validation":
        abl = deepcopy(models["v27"])
        for r in study.ROLES:
            w = abl[r]["context_rank"]
            for i in range(len(w)):
                if i % 8 in (1, 2, 3, 7):
                    w[i] = 0.0
        models.update(v27_bc=load("bc"), v27_plain=load("plain"), v27_drop=abl)
        a, data = study.prev.grid(-1, workers=12)
        study.launch(a, data, models)
    elif split == "stress":
        a, data = prior.stress(models)
    else:
        raise ValueError(split)
    rows = []
    for m in ("UB", "v25", "v26", *models):
        for row, _, _, ev in study.sim.episodes(a, data, m, False):
            if m in models:
                prior.audit_history(ev)
            if row["window"]:
                rows.append(row)
    study.write(study.ROOT / (split + ".csv"), rows)


if __name__ == "__main__":
    run(sys.argv[1])
