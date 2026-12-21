"""Route a new history to a single frozen policy using held-out teacher scores."""

import csv
import json
from statistics import mean

import train_servegen_v15 as train

run = train.run
gauss = run.old.old.gauss
POLICIES = ("SA", "v14", "full_pre", "release", "bounded")


def returns(a, rows, profiles):
    # Fit the continuation and both actors without the scored customer.
    priors = train.continuations()
    with (a.root / "bounded_cv.csv").open() as f:
        bounded = {
            (int(r["client"]), r["level"]): float(r["utility"])
            for r in csv.DictReader(f)
        }
    results = []
    for c, prior in priors.items():
        data = train.samples(
            [r for r in rows if r["client"] != c], profiles, "full", prior
        )
        models, _ = train.train(data, "full")
        models["pg"].update(risk=1.0, margin=0.35)
        models["pre"].update(risk=1.0, margin=0.0)
        for r in rows:
            if c != r["client"]:
                continue
            values = {"client": c, "level": r["level"], "SA": 0.0}
            for m, model in (
                ("v14", prior),
                ("full_pre", models["pre"]),
                ("release", models["pg"]),
            ):
                values[m] = 0.0
                for e in r["events"]:
                    n, _ = run.old.actor.decide(e["obs"], profiles[str(c)], model)
                    if n:
                        values[m] = run.old.utility(e["labels"][n - 1]["effect"])
                        break
            values["bounded"] = bounded[c, r["level"]]
            results.append(values)
    if len(results) != len(rows):
        raise ValueError("incomplete held-out policy map")
    return results


def route(keys, query, kind, records):
    ids = gauss.neighbors(keys, query, kind, 3)
    values = {m: mean(r[m] for r in records if r["client"] in ids) for m in POLICIES}
    return dict(
        kind=kind, neighbors=ids, policy=max(POLICIES, key=values.get), **values
    )


def main(a):
    profiles = json.loads((a.root / "profiles.json").read_text())
    rows = json.loads((a.root / "teacher.json").read_text())
    records = returns(a, rows, profiles)
    run.exp.cal.write(a.root / "oof.csv", records)
    data = run.exp.prepare(run.previous(a))
    teacher = {r["client"] for r in rows}
    keys = {c: gauss.history(data[c]) for c in sorted(teacher)}
    routes = []
    for c, w in run.data(a).items():
        if w["split"] == "online":
            continue
        query = gauss.history(w)
        if c in teacher or run.old.old.profile(query) != profiles[str(c)]:
            raise ValueError("invalid query history")
        for kind in ("g8_xy", "gamma"):
            item = route(keys, query, kind, records)
            routes.append(dict(client=c, **item))
            print(c, kind, item["policy"], item["neighbors"], flush=True)
    if any(run.old.old.profile(keys[c]) != profiles[str(c)] for c in keys):
        raise ValueError("teacher history mismatch")
    run.exp.cal.pin(a.root / "routes.json", routes)


if __name__ == "__main__":
    main(run.options())
