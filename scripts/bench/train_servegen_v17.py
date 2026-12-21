"""Cross-fit a pressure-aware actor on paired ServeGen teacher trees only."""

import json
from statistics import mean

import numpy as np
import servegen_v17 as study
import train_servegen_v16 as prev

from src.serving.schedule.policy import risk_actor as actor

exp, old, pg = study.exp, study.old, prev.pg
SOURCE = study.prev.teacher.ROOT
MARGINS = (0.0, 0.15, 0.35, 0.6, 1.0)
DIM = 9


def target(item):
    r, p = item["effect"], item["p_cost"]
    # Independent heads preserve observed TPS and tail changes. Increased P
    # waiting can coexist with lower end-to-end time.
    return np.array(
        [
            old.utility(r) / pg.prev.SCALE,
            -r["e2e_pct"] / 2,
            -r["p99_pct"] / 4,
            r["out_tps_pct"] / 4,
            -p["held"],
            -p["following"],
            max(0.0, r["p99_pct"] - 1) / 4,
            max(0.0, -1 - r["out_tps_pct"]) / 4,
            float(not r["safe"]),
        ]
    )


def samples(data, coef, prior):
    rows = []
    for r in data["trees"]:
        profile = data["profiles"][str(r["client"])]
        follow = np.zeros(DIM)
        path = []
        for e in reversed(r["events"]):
            obs = e["obs"]
            x = actor.features(obs, profile, coef)
            y = np.vstack([follow, *map(target, e["labels"])])
            path.append((x, y, [pg.ZERO, *[item["effect"] for item in e["labels"]]]))
            wait, _ = old.actor.decide(obs, profile, prior)
            follow = y[wait].copy()
        rows.append((r["client"], path[::-1]))
    return rows


def train(a):
    data = json.loads((SOURCE / "training.json").read_text())
    priors = pg.continuations()
    cv = {(stage, m): [] for stage in ("pre", "pg") for m in MARGINS}
    if set(priors) != {r["client"] for r in data["trees"]}:
        raise ValueError("missing continuation")
    for c, prior in priors.items():
        coef = prev.fit_time(data["times"], c)
        rows = samples(data, coef, prior)
        models, _ = pg.train([r for r in rows if r[0] != c], "risk")
        for (stage, m), effects in cv.items():
            effects.extend(
                prev.execute(path, dict(models[stage], stage=stage, margin=m))
                for client, path in rows
                if client == c
            )
    table = [
        prev.score({"stage": stage, "margin": m}, effects)
        for (stage, m), effects in cv.items()
    ]
    exp.cal.write(a.root / "cv.csv", table)
    best = max(table, key=lambda r: (r["utility"], -r["breaches"]))
    coef = prev.fit_time(data["times"])
    rows = samples(data, coef, json.loads((old.t.ROOT / "teacher.json").read_text()))
    models, trace = pg.train(rows, "risk")
    exp.cal.write(a.root / "gradient.csv", trace)
    for stage, model in models.items():
        winner = max(
            (r for r in table if r["stage"] == stage),
            key=lambda r: (r["utility"], -r["breaches"]),
        )
        artifact = dict(
            model,
            kind="risk_v17",
            stage=stage,
            margin=winner["margin"],
            coef=coef,
            training=exp.sg.sha(SOURCE / "training.json"),
        )
        exp.cal.pin(a.root / f"risk_{stage}.json", artifact)
        if stage == best["stage"]:
            exp.cal.pin(a.root / "risk.json", artifact)
    print("selected", best, flush=True)


def validation(a):
    # Fixed after model and threshold selection.
    profiles = json.loads((study.prev.v15.ROOT / "profiles.json").read_text())
    rows = json.loads((study.prev.v15.ROOT / "validation.json").read_text())
    results = []
    for root, name in ((SOURCE, "pg"), (a.root, "risk_pre"), (a.root, "risk_pg")):
        model = json.loads((root / (name + ".json")).read_text())
        selected = []
        for r in rows:
            for e in r["events"]:
                n, _ = old.actor.decide(e["obs"], profiles[str(r["client"])], model)
                if n:
                    selected.append(e["labels"][n - 1]["effect"])
                    break
            else:
                selected.append(
                    dict.fromkeys(
                        [
                            "gain",
                            "p99_pct",
                            "out_tps_pct",
                            "e2e_pct",
                            "ttft_pct",
                            "tpot_pct",
                        ],
                        0.0,
                    )
                    | {"safe": True}
                )
        results.append(
            {
                "method": name,
                "count": len(selected),
                "utility": mean(map(old.utility, selected)),
                "breaches": sum(not e["safe"] for e in selected),
                **{
                    k: mean(e[k] for e in selected)
                    for k in (
                        "gain",
                        "e2e_pct",
                        "p99_pct",
                        "out_tps_pct",
                        "ttft_pct",
                        "tpot_pct",
                    )
                },
            }
        )
    exp.cal.write(a.root / "validation.csv", results)


if __name__ == "__main__":
    args = study.options()
    train(args)
    validation(args)
