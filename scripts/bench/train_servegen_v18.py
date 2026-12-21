"""Offline, full-information contextual policy gradient over discrete PD pairs."""

import json
from statistics import mean

import map_servegen_v18 as table
import numpy as np

ROOT, exp, MENU = table.study.ROOT, table.exp, table.MENU
TRAIN = ROOT / "teacher"
SCALE = 0.01
HEADS = ("utility", "mean_cost", "worst_tail", "worst_throughput_loss", "gain")
# Shared P, D effects, plus a regularized residual for each joint choice.
FACTORS = np.asarray(
    [
        [
            float(m in group)
            for group in (
                ("AA", "AS"),
                ("SA", "SS", "pg", "pgSS", "pgR"),
                ("pg", "pgSS", "pgR"),
                ("AS", "SS", "pgSS", "US", "pgR"),
                ("pgR",),
            )
        ]
        for m in MENU
    ]
)
BASIS = np.column_stack((FACTORS, np.eye(len(MENU)) * 0.75))
BASIS[0] = 0


def features(profile):
    p, d = (np.asarray(profile[k]["log_q"], float) for k in ("prefill", "decode"))
    if any(
        q.shape != (6,) or not np.isfinite(q).all() or np.any(np.diff(q) < 0)
        for q in (p, d)
    ):
        raise ValueError("invalid Gauss8 quantiles")
    return np.r_[p, d, p[4] - p[1], d[4] - d[1], p[1] - d[1]]


def design(x):
    return np.einsum("ai,j->aij", BASIS, np.r_[1, x / np.sqrt(len(x))]).reshape(
        len(MENU), -1
    )


def targets(pair):
    return [
        mean(table.old.utility(r) for r in pair) / SCALE,
        mean(r["e2e_pct"] for r in pair),
        max(r["p99_pct"] for r in pair),
        max(-r["out_tps_pct"] for r in pair),
        mean(r["gain"] for r in pair) / SCALE,
    ]


def samples(rows, profiles):
    keys = {(r["client"], r["level"], r["method"]): r for r in rows}
    expected = {
        (c, l, m)
        for _, c, _ in exp.entries()["teacher"]
        for l in table.last.LOADS
        for m in (MENU if c in table.study.TEACHER else exp.METHODS)
    }
    if (
        set(keys) != expected
        or len(keys) != len(rows)
        or {str(c) for c, _, _ in keys} != set(profiles)
    ):
        raise ValueError("unexpected teacher coverage")
    data = {}
    for c in sorted({r["client"] for r in rows}):
        menu = MENU if c in table.study.TEACHER else exp.METHODS
        labels = {m: [keys[c, l, m] for l in table.last.LOADS] for m in menu}
        data[c] = (features(profiles[str(c)]), labels)
    return data


def softmax(z):
    prob = np.exp(z - z.max())
    return prob / prob.sum()


def improve(x, y, initial, steps):
    """Differentiate E_pi[observed utility] - .2 KL(pi || teacher)."""
    weights = initial.copy()
    for _ in range(steps):
        gradients = []
        for a, q in zip(x, y, strict=True):
            p = softmax(a @ weights)
            advantage = q - 0.2 * (a @ (weights - initial))
            gradients.append(a.T @ (p * (advantage - p @ advantage)))
        weights += 0.04 * np.mean(gradients, axis=0)
    return weights


def fit(data, steps):
    raw = np.stack([x for x, _ in data.values()])
    mu = raw.mean(0)
    sd = raw.std(0).clip(0.25)
    designs, labels = [], []
    for x, rows in data.values():
        designs.append(
            design(((x - mu) / sd).clip(-3, 3))[[MENU.index(m) for m in rows]]
        )
        labels.append(np.array([targets(pair) for pair in rows.values()]))
    X = np.vstack(designs)
    y = np.vstack(labels)
    # Dual ridge, no missing-arm imputation. UB is exactly zero by construction.
    weights = X.T @ np.linalg.solve(X @ X.T + 2 * np.eye(len(X)), y)
    weights[:, 0] = improve(designs, [v[:, 0] for v in labels], weights[:, 0], steps)
    return {
        "menu": list(MENU),
        "heads": list(HEADS),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "weights": weights.tolist(),
        "steps": steps,
    }


def predict(model, x):
    if model["menu"] != list(MENU) or model["heads"] != list(HEADS):
        raise ValueError("policy schema changed")
    z = ((x - model["mu"]) / model["sd"]).clip(-3, 3)
    pred = design(z) @ np.asarray(model["weights"])
    if not np.isfinite(pred).all():
        raise ValueError("invalid policy predictions")
    return pred


def select(pred, limit):
    keep = [
        i
        for i, (utility, _, tail, loss, gain) in enumerate(pred)
        if max(tail, loss) <= limit and gain > 0 and utility > 0
    ]
    return MENU[max(keep, key=lambda i: pred[i, 0])] if keep else "UB"


def decide(model, profile):
    return select(predict(model, features(profile)), model["limit"])


def tune(data):
    sweep = []
    for steps in (0, 40):
        folds = {}
        for c, (x, rows) in data.items():
            if tuple(rows) != MENU:
                continue
            subset = {k: v for k, v in data.items() if k != c}
            folds[c] = predict(fit(subset, steps), x)
        for limit in (0.0, 0.5, 1.0):
            choices = {c: select(pred, limit) for c, pred in folds.items()}
            chosen = [r for c, m in choices.items() for r in data[c][1][m]]
            sweep.append(
                dict(
                    steps=steps,
                    limit=limit,
                    utility=mean(table.old.utility(r) for r in chosen),
                    gain=mean(r["gain"] for r in chosen),
                    breaches=sum(not r["safe"] for r in chosen),
                    active=sum(m != "UB" for m in choices.values()),
                    **{f"c{c}": m for c, m in choices.items()},
                )
            )
    return sweep


def compare_inputs(data):
    """Use the same heads, folds and threshold grid for simpler descriptors."""
    source = json.loads((exp.ROOT / "gauss8.json").read_text())["profiles"]
    scores = []
    for name in ("constant", "gamma", "decode", "gauss8"):
        inputs = {}
        for c, (x, labels) in data.items():
            record = source[str(c)]
            np.testing.assert_allclose(x, features(record), rtol=0, atol=1e-10)
            compact = {
                "constant": np.zeros(1),
                "gamma": np.log([record["gamma"]]),
                "decode": x[6:12],
                "gauss8": x,
            }[name]
            inputs[c] = (compact, labels)
        scores.extend(dict(descriptor=name, **row) for row in tune(inputs))
    exp.cal.write(ROOT / "descriptors.csv", scores)
    return [
        {k: v for k, v in row.items() if k != "descriptor"}
        for row in scores
        if row["descriptor"] == "gauss8"
    ]


def fingerprint():
    return {
        name: exp.sg.sha(TRAIN / name)
        for name in ("labels.json", "train_profiles.json", "pg.json", "streams.json")
    }


def load():
    model = json.loads((ROOT / "router.json").read_text())
    if model["training"] != fingerprint():
        raise ValueError("training data changed")
    return model


def train():
    data = samples(
        json.loads((TRAIN / "labels.json").read_text()),
        json.loads((TRAIN / "train_profiles.json").read_text()),
    )
    sweep = compare_inputs(data)
    exp.cal.write(ROOT / "cv.csv", sweep)
    best = max(
        sweep, key=lambda v: (v["utility"], -v["breaches"], -v["steps"], -v["limit"])
    )
    model = fit(data, best["steps"])
    model.update(limit=best["limit"], training=fingerprint())
    exp.cal.pin(ROOT / "router.json", model)
    print(best)


if __name__ == "__main__":
    train()
