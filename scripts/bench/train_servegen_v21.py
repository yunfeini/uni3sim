"""V21 stopping learner with causal handoff observations and explicit risk costs."""

import argparse
import itertools
import json
from statistics import mean

import numpy as np
import servegen_v21 as sim

train = sim.previous.learn
exp, root, table = sim.exp, sim.ROOT, train.table
actor = table.actor
CONTEXT = ("pair", "handoff", "distribution")


def snapshot(paths, t):
    # Reconstruct event-ledger membership. Never expose a future timestamp,
    # realized response length, or unarrived prompt to the learner.
    waiting = []
    prefill = []
    copies = 0
    for p in paths:
        if p["arrival"] > t:
            continue
        if p["p_end"] > t:
            prefill.append(p["x"])
        elif p["handoff"] > t:
            waiting.append(p["p_end"])
        elif p["handoff"] + p["link_wait"] + p["transfer"] > t + 1e-10:
            copies += 1
    return {
        "now": t,
        "pending": len(waiting),
        "oldest": t - min(waiting, default=t),
        "copying": copies,
        "prefill": len(prefill),
        "prompt": sum(prefill),
    }


def enrich(split):
    ref = sim.run.ROOT / split
    rows = json.loads((ref / "map.json").read_text())
    data = json.loads((ref / "streams.json").read_text())
    a = argparse.Namespace(split=split, source=exp.cal.ROOT, root=ref)
    paths = {}
    for c, w in data.items():
        ds, requests, spec = sim.run.stream(a, int(c), w, "keep")
        groups, pools, _ = sim.run.audit.read(ref / "keep", ds, "keep", requests, spec)
        obs = table.events(
            pools["decode-0"]["phase_gate"], spec["phase_gate"]["decode_event"]
        )
        paths[int(c)] = groups, obs
    for r in rows:
        groups, obs = paths[r["client"]]
        for b in r["items"]:
            j = b["window"]
            if obs[j] != b["events"]:
                raise ValueError("V20 prefix drift")
            for e in b["events"]:
                e["obs"]["kv"] = snapshot(groups[j], e["t"])
        train.prepare(r)
    return rows


def fit(rows, context, steps):
    model = train.fit(rows, context, "marginal", steps)
    design = []
    targets = []
    for r in rows:
        for b in r["items"]:
            for i, e in enumerate(b["events"]):
                x = actor.features(e["obs"], r["profile"], context)
                design.append(actor.encode(x, model["mu"], model["sd"]))
                cf = b["arms"][train.MENU[i + 1]]["marginal"]
                # Express positive handoff cost in units of .01 reward.
                kv = 3 * 6 * cf["kv_wait_ms"] / 1000 / r["scale"] / train.SCALE
                targets.append(
                    [
                        max(0, kv),
                        max(0, cf["p99_pct"] - 1),
                        max(0, -1 - cf["out_tps_pct"]),
                    ]
                )
    z = np.array(design)
    reg = np.full(z.shape[1], 2.0)
    reg[0] = 0.5
    model["risk_heads"] = np.linalg.solve(
        z.T @ z + np.diag(reg), z.T @ np.clip(targets, 0, 5)
    ).tolist()
    return model


def load():
    model = json.loads((root / "actor.json").read_text())
    if model["training"] != train.fingerprint():
        raise ValueError("changed teacher data")
    return model


def train_only():
    rows = enrich("teacher")
    clients = sorted(sim.run.old.study.TEACHER)
    if len(rows) != 24 or {r["client"] for r in rows} != set(clients):
        raise ValueError("wrong teacher split")
    results = []
    for context, steps in itertools.product(CONTEXT, (0, 15)):
        folds = []
        for c in clients:
            model = fit([r for r in rows if r["client"] != c], context, steps)
            folds.extend((r, model) for r in rows if r["client"] == c)
        for margin, penalty in itertools.product((0.0, 0.1, 0.3), (0.0, 0.5, 1.0, 2.0)):
            s = train.evaluate(
                [(r, dict(m, margin=margin, penalty=penalty)) for r, m in folds]
            )
            results.append(
                dict(context=context, steps=steps, margin=margin, penalty=penalty, **s)
            )
    exp.cal.write(root / "cv.csv", results)

    def rank(s):
        return (s["utility"], -s["breaches"], -s["steps"], -s["penalty"])

    # Freeze the best active handoff policy. Keep the simpler pair-only
    # alternative and no-op visible as controls even if they win overall.
    best = max(
        (s for s in results if s["context"] != "pair" and s["swaps"] > 0), key=rank
    )
    model = fit(rows, best["context"], best["steps"])
    model.update(
        margin=best["margin"], penalty=best["penalty"], training=train.fingerprint()
    )
    exp.cal.pin(root / "actor.json", model)
    print("selected", best, "overall", max(results, key=rank), flush=True)


def replay(split):
    rows = enrich(split)
    model = load()
    old = train.load()
    cells = []
    for r in rows:
        if r["items"][0]["window"] < exp.WARM:
            continue
        policy = dict(model, penalty=0.0)
        actions = {
            "UB": (0,) * 6,
            "V20": train.chosen(r, old),
            "raw": train.chosen(r, policy),
            "V21": train.chosen(r, model),
            "bound": tuple(train.best(r)),
        }
        for name, plan in actions.items():
            i = r["lookup"][plan]
            outcome = {k: float(v[i]) for k, v in r["scores"].items()}
            cells.append(
                dict(
                    client=r["client"],
                    level=r["level"],
                    method=name,
                    choice=" ".join(map(str, plan)),
                    swaps=sum(i > 0 for i in plan),
                    **outcome,
                )
            )
    exp.cal.write(root / (split + "_paired.csv"), cells)
    for name in actions:
        selected = [v for v in cells if v["method"] == name]
        print(
            split,
            name,
            round(mean(v["gain"] for v in selected), 6),
            sum(v["breaches"] for v in selected),
        )


if __name__ == "__main__":
    train_only()
    for split in sim.run.SPLITS:
        replay(split)
