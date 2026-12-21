"""Native ServeGen PD experiments, matched arrivals for each update."""

import json
from types import SimpleNamespace

import servegen_v23 as old

ROOT = old.ROOT.with_name("servegen_v24")
STEPS = 8
pin = old.exp.cal.pin


def grid(step, workers=4):
    root = ROOT / ("validation" if step < 0 else f"round{step}")
    a = SimpleNamespace(root=root, source=old.exp.cal.ROOT, workers=workers)
    file = root / "inputs.json"
    data = old.cases(step, clients=(129, 7, 31, 58) if step >= 0 else old.VALID)
    for w in data.values():
        rows = w["rows"]
        for i in range(32, 56):
            rows[i]["arrival_s"] = rows[32 + (i - 32) // 8 * 8]["arrival_s"]
    pin(file, data)
    return a, data


def stream(a, c, w, m):
    if m == "UB":
        return old.stream(a, c, w, m)
    ds, rows, spec = old.prev.sim.stream(a, c, w, "renew")
    model = json.loads((a.root / m / "actor.json").read_text())
    cfg = {"model": model, "profile": old.upper.shared(), "handoff": "renew"}
    if w.get("explore"):
        cfg["sample_seed"] = w["seed"] + 800000
    spec["phase_gate"]["decode_event"] = cfg
    return ds, rows, spec


def run(step, models, workers=4):
    a, data = grid(step, workers)
    for m, model in models.items():
        if model:
            pin(a.root / m / "actor.json", model)
    old.launch(
        a,
        [(c, dict(w, explore=step >= 0), m) for c, w in data.items() for m in models],
        stream,
        min_updates=2,
    )
    return a, data


def initial():
    d = json.loads((old.ROOT / "validation/warm/actor.json").read_text())
    # Short-prompt prior via two tanh units. No external examples.
    import numpy as np

    rng = np.random.default_rng(240)
    p = {
        k: (
            rng.normal(0, 0.04, np.shape(v)).tolist()
            if k.endswith("weight")
            else np.zeros_like(v).tolist()
        )
        for k, v in d.items()
        if k != "kind"
    }
    p["kind"] = "neural_rank"
    p["encoder.weight"][0][1] = 2.0
    p["hidden.weight"][0][0] = 1.0
    p["head.weight"][0][0] = -1.0
    return {"kind": "dual_rank", "prefill": p, "decode": d}


ROLES = ("prefill", "decode")


def read(a, c, w, m):
    ds, rows, spec = stream(a, c, w, m)
    (paths,), pools, digest = old.audit.read(
        a.root / m, ds, m, rows, spec, continuous=True
    )
    groups = [paths[:8], paths[8:32], paths[32:]]
    events = [[], [], []]
    for j, g in enumerate(groups):
        if g[0]["arrival"] != 10 * j or max(p["finish"] for p in g) >= 10 * (j + 1):
            raise ValueError("overlap")
    for role in ROLES:
        key = role + "-0"
        pool = pools[key]
        old.audit.check_updates(groups, key, "UB", pool["window_records"])
        if m != "UB":
            for e in pool["phase_gate"]["trajectory"]:
                j = e["window"]
                if role == "decode":
                    snap = old.prev.fit.snapshot(groups[j], e["t"])
                    if any(abs(e["kv"][k] - v) > 1e-8 for k, v in snap.items()):
                        raise ValueError("handoff mismatch")
                events[j].append(dict(e, role=role))
    for ev in events:
        ev.sort(key=lambda e: e["t"])
    return groups, events, digest


def episodes(a, data, m, explore):
    for c, w in data.items():
        controls, _, ref = read(a, c, w, "UB")
        groups, events, sig = read(a, c, dict(w, explore=explore), m)
        if sig != ref:
            raise ValueError("unmatched streams")
        for j, (g, b, ev) in enumerate(zip(groups, controls, events, strict=True)):
            score = old.audit.score([g])
            delta = old.prev.fit.table.difference(score, old.audit.score([b]))
            row = dict(client=c, window=j, method=m, **score, **delta)
            for r in ROLES:
                local = [e for e in ev if e["role"] == r]
                row[r] = len(local)
                row[r + "_changes"] = sum(e["action"] for e in local)
            yield row, g, b, ev


if __name__ == "__main__":
    for step in range(STEPS):
        run(step, {"UB": None})
    run(-1, {"UB": None})
