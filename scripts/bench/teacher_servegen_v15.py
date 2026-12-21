"""Causal state reconstruction and per-request labels on audited paired paths."""

import json
from statistics import mean

import numpy as np
import servegen_v15 as run

exp, old = run.exp, run.old
t = old.t
EPS = 1e-9


def snapshot(group, members):
    now = group[members[0]]["p_start"]
    # Only membership of already arrived requests at 'now' is observed.
    ages = []
    pending = []
    for p in group:
        if p["arrival"] > now + EPS:
            continue
        if p["p_start"] > now + EPS:
            pending.append(p["x"])
            continue
        if p["handoff"] > now + EPS or p["finish"] <= now + EPS:
            continue
        start = p["handoff"] + p["link_wait"] + p["transfer"] + p["d_wait"]
        if start <= now + EPS:
            ages.append(round(max(0.0, now - start), 8))
    return {"ages": sorted(ages), "backlog": pending}


def membership(b, m, n):
    held = set(sorted(m, key=lambda i: (b[i]["x"], i))[-n:])
    now = b[m[0]]["p_start"]
    for i, r in enumerate(b):
        yield (
            "deferred"
            if i in held
            else "admitted"
            if i in m
            else "following"
            if r["p_start"] > now
            else "prior"
        )


def targets(g, b, m, n):
    labels = {"admitted": 0.0, "deferred": 0.0, "following": 0.0, "prior": 0.0}
    for key, p, r in zip(membership(b, m, n), g, b, strict=True):
        labels[key] += 1000 * (p["e2e"] - r["e2e"]) / len(g)

    def tail(paths):
        return float(np.percentile([p["e2e"] for p in paths], 99))

    labels["tail"] = 1000 * (tail(g) - tail(b))
    labels["busy"] = 1000 * (
        max(p["finish"] - g[0]["arrival"] for p in g)
        - max(p["finish"] - b[0]["arrival"] for p in b)
    )
    if (
        abs(
            sum(labels[k] for k in ("admitted", "deferred", "following", "prior"))
            - 1000 * (mean(p["e2e"] for p in g) - mean(p["e2e"] for p in b))
        )
        > 1e-7
    ):
        raise ValueError("bad mean attribution")
    scale = mean(p["x"] + p["y"] for p in b) / 250
    labels["scale"] = scale
    return labels


def trees(a, data, split):
    v14 = run.previous(a)
    for case in old.prev.cases(
        v14, {c: w for c, w in data.items() if w["split"] == split}
    ):
        c, l, b, _ = case
        states, arms = old.read_case(v14, *case)
        values = old.effects(arms)
        rows = []
        for k, (obs, m) in enumerate(zip(states, t.events(b), strict=True)):
            obs = {**obs, **snapshot(b, m)}
            if len(obs["ages"]) != round(4 * obs["pressure"][0]):
                raise ValueError(("age mismatch", c, l, k, obs))
            labels = []
            for n in range(1, len(m)):
                labels.append(
                    {"effect": values[k, n], "cost": targets(arms[k, n], b, m, n)}
                )
            rows.append({"obs": obs, "labels": labels})
        yield {"client": c, "level": l, "events": rows}


def prepare(a):
    data = exp.prepare(run.previous(a))
    extra = run.data(a)
    profiles = {
        int(c): v for c, v in json.loads((t.ROOT / "profiles.json").read_text()).items()
    }
    for c, w in extra.items():
        if w["split"] == "holdout":
            profiles[c] = old.old.profile(old.old.gauss.history(w))
    exp.cal.pin(a.root / "profiles.json", profiles)
    for split in ("teacher", "validation"):
        out = list(trees(a, data, split))
        exp.cal.pin(a.root / (split + ".json"), out)
        print(split, len(out), sum(len(t["events"]) for t in out), flush=True)


if __name__ == "__main__":
    prepare(run.options())
