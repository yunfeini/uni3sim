import sys

import servegen_v29 as study
import validate_servegen_v26 as prior


def run(split):
    sim = study.sim
    models = {
        k: study.load(study.root / f"{v}.json")
        for k, v in (
            ("v29", "final"),
            ("v29_plain", "v29_plain_6"),
            ("v29_bc", "teacher"),
        )
    }
    if split == "validation":
        a, data = sim.prev.grid(-1, workers=10)
        sim.launch(a, data, models)
    elif split == "stress":
        a, data = prior.stress(models)
    else:
        raise ValueError(split)
    rows = []
    for m in ("UB", "v25", "v27", "v28", *models):
        for row, _, _, ev in sim.sim.episodes(a, data, m, False):
            if m in models:
                prior.audit_history(ev)
            if row["window"]:
                rows.append(row)
    sim.write(study.root / (split + ".csv"), rows)


if __name__ == "__main__":
    run(sys.argv[1])
