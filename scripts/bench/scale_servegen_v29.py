"""Post-hoc sensitivity on ServeGen only; never select on the external traces."""

from concurrent.futures import ThreadPoolExecutor

import report_servegen_v25 as report
import servegen_v29 as study
import validate_servegen_v26 as prior


def run(split):
    sim = study.sim
    models = {}
    for k in (25, 50):
        model = study.load(study.root / "final.json")
        model["prefill"]["delay_scale"] = k / 100
        models[f"v29_{k}"] = model
    if split == "validation":
        a, data = sim.prev.grid(-1, workers=8)
        sim.launch(a, data, models)
    else:
        a, data = prior.stress(models)
    rows = []
    for m in models:
        for row, _, _, ev in sim.sim.episodes(a, data, m, False):
            prior.audit_history(ev)
            if row["window"]:
                rows.append(row)
    path = study.root / f"scale_{split}.csv"
    sim.write(path, rows)
    return [
        report.summarize([r for r in report.read(path) if r["method"] == m], m, split)
        for m in models
    ]


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        result = [r for rows in pool.map(run, ("validation", "stress")) for r in rows]
    study.sim.write(study.root / "scales.csv", result)
