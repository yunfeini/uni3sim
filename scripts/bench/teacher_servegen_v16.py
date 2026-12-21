"""Real paired P service times and downstream costs from the ServeGen action trees."""

import json

import servegen_v15 as v15
import teacher_servegen_v15 as prior

old, exp = v15.old, v15.exp
ROOT = v15.ROOT.with_name("servegen_v16")


def options():
    a = exp.options()
    if a.root == exp.ROOT:
        a.root = ROOT
    return a


def service(g):
    for t in sorted({r["p_start"] for r in g}):
        block = [r for r in g if r["p_start"] == t]
        yield {
            "tokens": [r["x"] for r in block],
            "ms": 1000 * max(r["p_run"] for r in block),
        }


def prepare(a):
    previous = v15.previous(a)
    data = exp.prepare(previous)
    table = json.loads((v15.ROOT / "teacher.json").read_text())
    profiles = json.loads((v15.ROOT / "profiles.json").read_text())
    teachers = {c: w for c, w in data.items() if w["split"] == "teacher"}
    times = []
    for (c, level, b, m), r in zip(
        old.prev.cases(previous, teachers), table, strict=True
    ):
        if (r["client"], r["level"]) != (c, level):
            raise ValueError("teacher key drift")
        states, arms = old.read_case(previous, c, level, b, m)
        effects = old.effects(arms)
        for k, (event, obs, ids) in enumerate(
            zip(r["events"], states, old.t.events(b), strict=True)
        ):
            if event["obs"] != {**obs, **prior.snapshot(b, ids)}:
                raise ValueError("teacher prefix mismatch")
            start = b[ids[0]]["p_start"]
            for n, item in enumerate(event["labels"], 1):
                path = arms[k, n]
                if item["effect"] != effects[k, n] or item["cost"] != prior.targets(
                    path, b, ids, n
                ):
                    raise ValueError("teacher effect mismatch")
                held = set(sorted(ids, key=lambda i: (b[i]["x"], i))[-n:])
                item["p_cost"] = {
                    "start": 1000
                    * min(
                        path[i]["p_start"]
                        - path[0]["arrival"]
                        - start
                        + b[0]["arrival"]
                        for i in held
                    ),
                    "held": 1000
                    * sum(path[i]["p_wait"] - b[i]["p_wait"] for i in held)
                    / len(b),
                    "following": 1000
                    * sum(
                        p["p_wait"] - ref["p_wait"]
                        for p, ref in zip(path, b, strict=True)
                        if ref["p_start"] > start
                    )
                    / len(b),
                }
        for g in arms.values():
            times.extend(dict(client=c, **rec) for rec in service(g))
    exp.cal.pin(
        a.root / "training.json",
        {
            "trees": table,
            "times": times,
            "profiles": {str(c): profiles[str(c)] for c in teachers},
        },
    )
    print(len(times), len(table))


if __name__ == "__main__":
    prepare(options())
