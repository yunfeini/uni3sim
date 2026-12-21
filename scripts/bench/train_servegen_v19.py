"""Teacher-only ridge initialization and exact, discrete policy gradients."""

import itertools
import json
from statistics import mean

import map_servegen_v19 as table
import numpy as np

exp, joint, root = table.exp, table.joint, table.ROOT
ARMS = joint.ARMS
TRAIN = root / "teacher"
SCALE = 0.01


def enumerate_scores(record, menu=ARMS):
    """All schedules in one load stratum. Never average batch percentiles."""
    rows = record["items"]
    choices = [menu if r["n"] else ("A",) for r in rows]
    indices = np.indices(tuple(map(len, choices))).reshape(len(rows), -1)
    busy = np.zeros(indices.shape[1])
    total = busy.copy()
    largest = []
    for row, arms, idx in zip(rows, choices, indices, strict=True):
        branch = [row["arms"][m] for m in arms]
        y = np.array([b["latency"] for b in branch])
        if y.shape != (len(arms), 12):
            raise ValueError("invalid cohort")
        largest.append(np.sort(y)[:, -2:][idx])
        busy += np.array([b["busy"] for b in branch])[idx]
        total += y.sum(1)[idx]
    size = 12 * len(rows)
    if size > 101:
        raise ValueError("need more than two order statistics")
    top = np.partition(np.hstack(largest), -2, axis=1)[:, -2:]
    tail = top[:, 1] + (top[:, 0] - top[:, 1]) * (size - 1) * 0.01
    e2e = total / size
    tps = record["tokens"] / busy
    reward = -(3 * e2e + 0.5 * tail) / record["scale"] + 0.5 * tps / 1000
    ub = record["ub"]
    gain = reward - ub["reward"]
    p99 = 100 * (tail / ub["p99"] - 1)
    loss = 100 * (1 - tps / ub["out_tps"])
    bad = (p99 > 1 + 1e-9) | (loss > 1 + 1e-9)
    u = gain - 0.02 * bad - 0.002 * (np.maximum(0, p99 - 1) + np.maximum(0, loss - 1))
    return {
        "gain": gain,
        "utility": u,
        "breaches": bad.astype(int),
        "e2e_pct": 100 * (e2e / ub["e2e"] - 1),
        "p99_pct": p99,
        "out_tps_pct": -loss,
    }


def tensor(record):
    active = [r for r in record["items"] if r["n"]]
    values = enumerate_scores(record)
    record["values"] = values
    record["active"] = active
    record["q"] = values["utility"].reshape((len(ARMS),) * len(active)) / SCALE


def target(item, kind, size):
    scale = size if kind == "marginal" else 1
    result = []
    for m in ARMS:
        effect = item["arms"][m][kind]
        result.append(
            [
                table.old.utility(effect) / SCALE,
                effect["e2e_pct"],
                effect["p99_pct"],
                -effect["out_tps_pct"],
                effect["gain"] / SCALE,
            ]
        )
    return np.clip(np.asarray(result) * scale, -8, 8)


def gradient(z, w, initial, q):
    """Exact derivative of pooled return minus KL to the teacher policy."""
    logits = z @ w
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    # For each event integrate out the other independent action draws.
    cond = []
    for k in range(len(z)):
        v = q
        for j in reversed(range(len(z))):
            if j != k:
                v = np.tensordot(v, p[j], axes=(j, 0))
        cond.append(v)
    value = np.asarray(cond) - 0.12 * (logits - z @ initial)
    return z.T @ (p * (value - (value * p).sum(1, keepdims=True)))


def fit(records, kind, context, steps):
    groups = [r for r in records if r["active"]]
    x = np.vstack([r["features"][context] for r in groups])
    mu, sd = x.mean(0), x.std(0).clip(0.02)
    z = np.stack([joint.encode(row, mu, sd) for row in x])
    y = np.stack(
        [target(item, kind, len(r["items"])) for r in groups for item in r["active"]]
    )
    # A is the zero-reward anchor, so no positive predicted advantage means pass.
    reg = np.full(z.shape[1], 2.0)
    reg[0] = 0.5
    w = np.linalg.solve(z.T @ z + np.diag(reg), z.T @ y.reshape(len(x), -1))
    if steps:
        grouped = np.split(z, np.cumsum([len(r["active"]) for r in groups[:-1]]))
        init = w[:, ::5].copy()
        for _ in range(steps):
            grad = np.mean(
                [
                    gradient(f, w[:, ::5], init, r["q"])
                    for f, r in zip(grouped, groups, strict=True)
                ],
                axis=0,
            )
            w[:, ::5] += 0.12 * grad
    return {
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "weights": w.tolist(),
        "kind": kind,
        "steps": steps,
        "context": context,
        "arms": list(ARMS),
    }


def outputs(record, policy):
    return [
        (
            joint.encode(x, policy["mu"], policy["sd"]) @ np.asarray(policy["weights"])
        ).reshape(len(ARMS), 5)
        for x in record["features"][policy["context"]]
    ]


def evaluate(folds, menu, risk):
    rows = []
    for r, out in folds:
        idx = 0
        for pred in out:
            idx = idx * len(ARMS) + ARMS.index(
                joint.choose(pred, {"risk": risk, "menu": menu})
            )
        rows.append({k: float(v[idx]) for k, v in r["values"].items()})
    return {
        k: mean(r[k] for r in rows) if k != "breaches" else int(sum(r[k] for r in rows))
        for k in rows[0]
    }


def fingerprint():
    return {
        k: exp.sg.sha(TRAIN / k)
        for k in ("trees.json", "pg.json", "profiles.json", "streams.json")
    }


def load():
    model = json.loads((root / "router.json").read_text())
    if model["training"] != fingerprint():
        raise ValueError("event teacher drift")
    return model


def train():
    records = json.loads((TRAIN / "trees.json").read_text())
    profiles = json.loads((TRAIN / "profiles.json").read_text())
    coef = json.loads((TRAIN / "pg.json").read_text())["coef"]
    clients = table.run.study.TEACHER
    keys = {(r["client"], r["level"], r["items"][0]["window"] < 12) for r in records}
    if len(keys) != len(records) or keys != set(
        itertools.product(clients, ("low", "high"), (True, False))
    ):
        raise ValueError("incomplete teacher folds")
    contexts = ("profile", "local", "cross")
    for r in records:
        tensor(r)
        r["features"] = {
            k: [
                joint.features(i["obs"], profiles[str(r["client"])], i["n"], coef, k)
                for i in r["active"]
            ]
            for k in contexts
        }
    sweep = []
    for context, kind, steps in itertools.product(
        contexts, ("burst", "marginal"), (0, 15)
    ):
        folds = []
        for c in clients:
            model = fit([r for r in records if r["client"] != c], kind, context, steps)
            folds.extend((r, outputs(r, model)) for r in records if r["client"] == c)
        for name, menu in [("joint", ARMS), ("prefill", ("A", "PA"))]:
            for risk in (0.0, 0.25, 1.0):
                sweep.append(
                    dict(
                        context=context,
                        kind=kind,
                        steps=steps,
                        risk=risk,
                        menu=name,
                        **evaluate(folds, menu, risk),
                    )
                )
    exp.cal.write(root / "cv.csv", sweep)
    for name, menu in [("joint", ARMS), ("prefill", ("A", "PA"))]:
        best = max(
            (r for r in sweep if r["menu"] == name),
            key=lambda r: (r["utility"], -r["breaches"], -r["steps"]),
        )
        print(name, best, flush=True)
        model = fit(records, best["kind"], best["context"], best["steps"])
        model.update(
            coef=coef, menu=list(menu), risk=best["risk"], training=fingerprint()
        )
        exp.cal.pin(
            root / ("router.json" if name == "joint" else "prefill.json"), model
        )


if __name__ == "__main__":
    train()
