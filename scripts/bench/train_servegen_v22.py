"""Fit the upper actor on paired ServeGen windows. Keep the V20 lower actor fixed."""

import itertools
import json
from statistics import mean

import map_servegen_v22 as study
import numpy as np

root, upper, exp, fit = study.root, study.upper, study.exp, study.fit
shared = study.shared
MENU = upper.MENU
K = len(MENU)
SCALE = 0.01
KL = 0.08


def unpack(record, k=K):
    items = record["items"]
    n = len(items)
    plans = np.indices((k,) * n).reshape(n, -1)
    if record["size"] == 12:
        lookup = np.full((4,) * n, -1)
        lookup[tuple(np.array(record["actions"]).T)] = np.arange(len(record["actions"]))
        ids = lookup[
            tuple(
                np.asarray(item["branches"])[i]
                for i, item in zip(plans, items, strict=True)
            )
        ]
        if np.any(ids < 0):
            raise ValueError("missing teacher branch")
    else:
        ids = np.arange(k**n)
    scores = {
        name: np.asarray(v)[ids].reshape((k,) * n)
        for name, v in record["scores"].items()
    }
    reward = scores["utility"] / SCALE
    active = [i for i, b in enumerate(items) if b["obs"] is not None]
    q = reward[tuple(slice(None) if j in active else 0 for j in range(n))]
    if any(np.ptp(reward, axis=i).max() > 1e-9 for i in set(range(n)) - set(active)):
        raise ValueError("effect without conflict")
    targets = []
    for i in range(len(active)):
        targets.append(q[(0,) * i + (slice(None),) + (0,) * (len(active) - i - 1)] * n)
    return dict(
        record, scores=scores, q=q, active=active, target=np.clip(targets, -5, 5)
    )


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def grad(q, z, w, start):
    """Exact derivative of pooled expected utility minus KL to the ridge initializer."""
    p = softmax(z @ w)
    prior = softmax(z @ start)
    # Collapse successive axes, then backpropagate through each contraction.
    states = []
    v = q
    for prob in p:
        mat = v.reshape(len(prob), -1)
        states.append(mat)
        v = prob @ mat
    tail = np.ones(1)
    deriv = np.empty_like(p)
    for i in reversed(range(len(p))):
        deriv[i] = states[i] @ tail
        tail = np.outer(p[i], tail).ravel()
    a = deriv - KL * np.log(p / prior)
    return z.T @ (p * (a - (a * p).sum(1, keepdims=True)))


def train(rows, context, steps):
    parts = [r for r in rows if r["active"]]
    x = np.stack(
        [
            upper.features(r["items"][i]["obs"], r["items"][i]["history"], context)
            for r in parts
            for i in r["active"]
        ]
    )
    model = {
        "context": context,
        "steps": steps,
        "mu": x.mean(0).tolist(),
        "sd": x.std(0).clip(0.05).tolist(),
    }
    z = np.stack([upper.design(v, model) for v in x])
    reg = np.full(z.shape[1], 2.0)
    reg[0] = 0.5
    start = np.linalg.solve(
        z.T @ z + np.diag(reg), z.T @ np.vstack([r["target"] for r in parts])
    )
    w = start.copy()
    batches = np.split(z, np.cumsum([len(r["active"]) for r in parts])[:-1])
    for _ in range(steps):
        g = np.mean(
            [grad(r["q"], b, w, start) for r, b in zip(parts, batches, strict=True)],
            axis=0,
        )
        w += 0.5 * g / max(1, np.linalg.norm(g))
    return dict(model, weights=w.tolist())


def choice(r, model):
    return tuple(
        MENU.index(upper.route(b["obs"], b["history"], model)) if b["obs"] else 0
        for b in r["items"]
    )


def outcome(r, plan):
    return {k: float(v[plan]) for k, v in r["scores"].items()}


def fingerprint():
    return {
        "teacher": exp.sg.sha(root / "map.json"),
        "lower": exp.sg.sha(fit.sim.run.ROOT / "actor.json"),
        "prior": exp.sg.sha(study.PRIOR),
    }


def rolling_model():
    return {"kind": "rolling", "lower": fit.load()}


def load():
    m = json.loads((root / "actor.json").read_text())
    if m["training"] != fingerprint() or m["lower"] != fit.train.load():
        raise ValueError("training drift")
    return m


def expanded_model():
    six = json.loads((root / "six.json").read_text())
    if (
        six["frozen_base"] != exp.sg.sha(root / "actor.json")
        or six["lower"] != exp.sg.sha(root / "rolling" / "actor.json")
        or six["actions"] != [*MENU, "Roll"]
    ):
        raise ValueError("expanded map drift")
    return dict(six, kind="hierarchy", lower=load()["lower"], rolling_lower=fit.load())


def run():
    rows = [unpack(r) for r in json.loads((root / "map.json").read_text())]
    clients = sorted(fit.sim.run.old.study.TEACHER)
    if len(rows) != 32 or {r["client"] for r in rows} != set(clients):
        raise ValueError("teacher split")
    records = []
    for context, steps in itertools.product(("profile", "queue", "joint"), (0, 15)):
        folds = {
            c: train([r for r in rows if r["client"] != c], context, steps)
            for c in clients
        }
        for margin in (0.0, 0.1, 0.3):
            scores = []
            total = 0
            for r in rows:
                plan = choice(r, dict(folds[r["client"]], margin=margin))
                total += sum(i != 0 for i in plan)
                scores.append(outcome(r, plan))
            records.append(
                dict(
                    context=context,
                    steps=steps,
                    margin=margin,
                    active=total,
                    **{
                        k: (sum if k == "breaches" else mean)(s[k] for s in scores)
                        for k in scores[0]
                    },
                )
            )
    exp.cal.write(root / "cv.csv", records)

    def rank(r):
        return r["utility"], -r["breaches"], -r["steps"]

    # The distribution-conditioned candidate is the prespecified treatment.
    selected = max(
        (r for r in records if r["context"] == "joint" and r["active"]), key=rank
    )
    print("selected", selected, "overall", max(records, key=rank), flush=True)
    model = train(rows, selected["context"], selected["steps"])
    model.update(
        kind="hierarchy",
        margin=selected["margin"],
        lower=fit.train.load(),
        training=fingerprint(),
    )
    exp.cal.pin(root / "actor.json", model)
    exp.cal.pin(root / "rolling" / "actor.json", rolling_model())


if __name__ == "__main__":
    run()
