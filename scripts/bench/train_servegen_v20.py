"""Teacher-only stopping policy. Exact offline gradient of the pooled load reward."""

import itertools
import json
from statistics import mean

import map_servegen_v20 as table
import numpy as np
from train_servegen_v19 import enumerate_scores

exp, actor, root, MENU = table.exp, table.actor, table.root, table.MENU
TRAIN = root / "teacher"
SCALE = 0.01
KL = 0.08


def prepare(r):
    # For load-level scoring, missing ordinal probes have identical paths
    # to keep. Only allow indices actually reached in the keep trajectory.
    rec = dict(r, items=[dict(b, n=1) for b in r["items"]])
    scores = enumerate_scores(rec, MENU)
    indices = np.indices((len(MENU),) * len(r["items"])).reshape(len(r["items"]), -1).T
    valid = (indices <= np.array([b["n"] for b in r["items"]])).all(1)
    r["actions"] = indices[valid]
    r["scores"] = {k: arr[valid] for k, arr in scores.items()}
    r["lookup"] = {tuple(a): i for i, a in enumerate(r["actions"])}
    r["q"] = r["scores"]["utility"] / SCALE


def chosen(r, policy):
    return tuple(
        next(
            (
                i + 1
                for i, e in enumerate(b["events"])
                if actor.select(e["obs"], r["profile"], policy)
            ),
            0,
        )
        for b in r["items"]
    )


def best(r):
    s = r["scores"]
    eligible = np.flatnonzero(s["breaches"] == 0)
    return r["actions"][eligible[s["gain"][eligible].argmax()]]


def design(r, context):
    return [
        np.array([actor.features(e["obs"], r["profile"], context) for e in b["events"]])
        for b in r["items"]
    ]


def stop_prob(z, w):
    """Rows: no swap, then stopping on the first, second, ... conflict."""
    logit = z @ w
    p = 1 / (1 + np.exp(-logit))
    surv = np.cumprod(np.r_[1.0, 1 - p])
    prob = np.r_[surv[-1], p * surv[:-1]]
    score = -np.cumsum(p[:, None] * z, axis=0)
    return prob, np.vstack([score[-1], score + z])


def gradient(r, features, w, initial):
    # Integrate over trajectories, including all probabilities of declining
    # earlier exchanges. The full-trajectory KL also penalizes changing reach.
    n = len(r["actions"])
    mass = np.ones(n)
    derivative = np.zeros((n, len(w)))
    log_ratio = np.zeros(n)
    for a, z in zip(r["actions"].T, features, strict=True):
        if not len(z):
            continue
        p, grad = stop_prob(z, w)
        prior, _ = stop_prob(z, initial)
        mass *= p[a]
        derivative += grad[a]
        log_ratio += np.log(p[a] / prior[a])
    return (mass * (r["q"] - KL * log_ratio)) @ derivative


def target(b, i, kind):
    # A unit is a 0.01 reward improvement. Fit a paired *advantage*,
    # not the raw size of either request.
    e = b["arms"][MENU[i + 1]][kind]
    excess = max(0, e["p99_pct"] - 1) + max(0, -1 - e["out_tps_pct"])
    value = e["gain"] - 0.02 * (not e["safe"]) - 0.002 * excess
    return np.clip((6 if kind == "marginal" else 1) * value / SCALE, -5, 5)


def fit(records, context, kind, steps):
    arrays = [design(r, context) for r in records]
    x = np.vstack([a for parts in arrays for a in parts if len(a)])
    mu = x.mean(0)
    sd = x.std(0).clip(0.02)
    z = np.stack([actor.encode(v, mu, sd) for v in x])
    y = np.array(
        [target(b, i, kind) for r in records for b in r["items"] for i in range(b["n"])]
    )
    reg = np.full(z.shape[1], 2.0)
    reg[0] = 0.5
    w = np.linalg.solve(z.T @ z + np.diag(reg), z.T @ y)
    start = w.copy()
    features = []
    pos = 0
    for parts in arrays:
        group = []
        for a in parts:
            group.append(z[pos : pos + len(a)])
            pos += len(a)
        features.append(group)
    for _ in range(steps):
        grad = np.mean(
            [gradient(r, f, w, start) for r, f in zip(records, features, strict=True)],
            0,
        )
        w += 0.5 * grad / max(1, np.linalg.norm(grad))
    return {
        "kind": kind,
        "context": context,
        "steps": steps,
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "weights": w.tolist(),
        "margin": 0.0,
    }


def evaluate(folds):
    results = []
    count = 0
    for r, model in folds:
        actions = chosen(r, model)
        count += sum(v > 0 for v in actions)
        i = r["lookup"][actions]
        results.append({k: float(v[i]) for k, v in r["scores"].items()})
    return dict(
        swaps=count,
        **{
            k: (sum if k == "breaches" else mean)(v[k] for v in results)
            for k in results[0]
        },
    )


def fingerprint():
    return {
        f: exp.sg.sha(TRAIN / f) for f in ("streams.json", "profiles.json", "map.json")
    }


def load():
    p = json.loads((root / "actor.json").read_text())
    if p["training"] != fingerprint():
        raise ValueError("training map drift")
    return p


def train():
    rows = json.loads((TRAIN / "map.json").read_text())
    clients = sorted(table.run.old.study.TEACHER)
    key = {(r["client"], r["level"], r["items"][0]["window"] < exp.WARM) for r in rows}
    if len(key) != len(rows) or key != set(
        itertools.product(clients, ("low", "high"), (False, True))
    ):
        raise ValueError("invalid teacher folds")
    for r in rows:
        prepare(r)
    sweep = []
    for p in [0, 0.5, 0.55, 0.60, 0.65, 0.7, 1.1]:
        model = {"kind": "guard", "min_probability": p}
        sweep.append(
            dict(
                kind="guard",
                context="confidence",
                steps=0,
                margin=p,
                **evaluate([(r, model) for r in rows]),
            )
        )
    for context, kind, steps in itertools.product(
        ("pair", "local", "profile"), ("burst", "marginal"), (0, 15)
    ):
        folds = []
        for c in clients:
            model = fit([r for r in rows if r["client"] != c], context, kind, steps)
            folds.extend((r, model) for r in rows if r["client"] == c)
        for margin in (0, 0.1, 0.3):
            result = evaluate([(r, dict(model, margin=margin)) for r, model in folds])
            sweep.append(
                dict(kind=kind, context=context, steps=steps, margin=margin, **result)
            )
    exp.cal.write(root / "cv.csv", sweep)
    # Compare the best active policy to the do-nothing alternative; report
    # an experimental frozen policy even if no intervention is recommended.
    key = lambda v: (v["utility"], -v["breaches"], -v["steps"], -v["swaps"])
    active = max((v for v in sweep if v["swaps"]), key=key)
    learned = max((v for v in sweep if v["swaps"] and v["kind"] != "guard"), key=key)
    print(
        "active", active, "learned", learned, "overall", max(sweep, key=key), flush=True
    )

    def final(v):
        if v["kind"] == "guard":
            return {"kind": "guard", "min_probability": v["margin"]}
        return dict(fit(rows, v["context"], v["kind"], v["steps"]), margin=v["margin"])

    model = final(active)
    model.update(training=fingerprint(), positive_cv=active["utility"] > 0)
    exp.cal.pin(root / "actor.json", model)
    exp.cal.pin(root / "learned.json", dict(final(learned), training=fingerprint()))


if __name__ == "__main__":
    train()
