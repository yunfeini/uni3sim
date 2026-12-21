"""Paired actor updates and client-cross-fitted mean latency risk for V9."""

import json

import numpy as np
import servegen_calibration as cal
import servegen_data as sg
import servegen_v9 as study
import torch
import train_servegen_v8 as prev
from reference_servegen_v9 import MANIFEST
from residual_actor import RISK_FEATURES, changes_admission, risk_features
from scipy.optimize import minimize
from scipy.special import expit

LIMIT = 0.35
METHODS = ("budget", "stratified", "admission", "risk")


def logistic(x, y, penalty=5.0, calibrate=False):
    # Return raw-space coefficients, intercept first.
    mu = x.mean(0)
    sd = x.std(0).clip(min=0.1)
    z = np.column_stack((np.ones(len(x)), (x - mu) / sd))
    l2 = np.full(z.shape[1], penalty)
    l2[0] = 0.1

    def obj(w):
        t = z @ w
        return np.logaddexp(0.0, t).sum() - t @ y + 0.5 * (l2 * w) @ w, z.T @ (
            expit(t) - y
        ) + l2 * w

    bounds = [(None, None), (0, None)] if calibrate else None
    fit = minimize(
        obj, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds
    )
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.x[1:] / sd
    return np.r_[fit.x[0] - mu @ w, w]


def logit(x, w):
    return x @ w[1:] + w[0]


def crossfit(x, y, clients):
    z = np.empty(len(y))
    for c in np.unique(clients):
        train = clients != c
        z[~train] = logit(x[~train], logistic(x[train], y[train]))
    return z


def calibrated(x, y, clients):
    scores = crossfit(x, y, clients)
    b, k = logistic(scores[:, None], y, penalty=1.0, calibrate=True)
    w = logistic(x, y) * k
    w[0] += b
    return w


def diagnose(x, y, clients):
    raw = expit(crossfit(x, y, clients))
    prob = np.empty(len(y))
    baseline = np.empty(len(y))
    for c in np.unique(clients):
        train = clients != c
        baseline[~train] = y[train].mean()
        # The calibration labels also exclude this outer client.
        w = calibrated(x[train], y[train], clients[train])
        prob[~train] = expit(logit(x[~train], w))
    return baseline, raw, prob


def strata(a):
    data = json.loads((a.root / "strata.json").read_text())
    allowed = cal.blocks(prev.windows(a.v8, "online"))
    keys = {(r["dataset"], r["role"], r["index"]) for r in data}
    if len(keys) != len(data) or any(
        ds not in allowed or role not in study.ROLES for ds, role, i in keys
    ):
        raise ValueError("invalid online rows")
    return data


def fit_risk(role, rows, batch, blocks):
    inputs, y = batch
    features = []
    records = []
    for e, x, target in zip(rows, inputs[0], y, strict=True):
        s = e["state"]
        if not changes_admission(s["items"]):
            continue
        b = blocks[e["dataset"]]
        scale = np.mean(
            [(r["input_tokens"] + r["output_tokens"]) / 250 for r in b["rows"]]
        )
        harm = -float(target[0]) * scale * 1000 / 3
        features.append(risk_features(s["features"], s["items"], int(x[-1])))
        records.append(
            {
                "role": role,
                "dataset": e["dataset"],
                "index": e["index"],
                "delta_ms": harm,
                "actual_change": e["changed_set"],
                "harm": int(harm > 1.0),
            }
        )
    x = np.array(features)
    labels = np.array([r["harm"] for r in records])
    clients = np.array([r["dataset"].split("_")[2] for r in records])
    probs = diagnose(x, labels, clients)
    stats = {"n": len(labels), "harm": int(labels.sum())}
    for name, p in zip(("prior", "raw", "calibrated"), probs, strict=True):
        stats[name] = float(np.mean((labels - p) ** 2))
        for r, q in zip(records, p, strict=True):
            r[name] = q
    w = calibrated(x, labels, clients)
    guard = {
        "role": role,
        "mode": "risk",
        "features": RISK_FEATURES,
        "coef": w.tolist(),
        "limit": LIMIT,
    }
    return guard, stats, records


def weights(a, method, role):
    if role == "prefill":
        return a.v8 / "updated/prefill.npz"
    return (
        a.root
        / ("budget" if method == "budget" else "stratified")
        / "updated"
        / (role + ".npz")
    )


def lock(a, create=False):
    study.check(a)
    files = ["strata.json", "risk.json", "training.json"]
    files.extend(
        str(weights(a, m, r).relative_to(a.root))
        for m in METHODS[:2]
        for r in study.ROLES
    )
    path = a.root / "frozen.json"
    if not create and not path.exists():
        raise ValueError("freeze before evaluation")
    cal.pin(
        path,
        {
            "reference": sg.sha(a.v8 / "final_frozen.json"),
            "windows": sg.sha(MANIFEST),
            "files": {f: sg.sha(a.root / f) for f in files},
        },
    )


def config(a, sc, method):
    if method not in METHODS:
        raise ValueError("unknown V9 model")
    cfg = prev.config(a.v8, a.source, a.v6, sc, "updated")
    role = "decode" if sc == prev.sim.PD else "colocated"
    path = weights(a, method, role)
    item = {"path": str(path), "sha256": sg.sha(path)}
    if method == "admission":
        item["guard"] = {"mode": "admission", "role": role}
    if method == "risk":
        item["guard"] = json.loads((a.root / "risk.json").read_text())[role]
    cfg["phase_gate"]["batch_actor"]["residual"][role] = item
    return cfg


def train(a):
    torch.set_num_threads(1)
    study.check(a)
    teacher = prev.rows(a.v8, a.source, "teacher")
    online = strata(a)
    blocks = {
        **cal.blocks(cal.prepare(a.source, "teacher")),
        **cal.blocks(prev.windows(a.v8, "online")),
    }
    stats, guards, audit = {}, {}, []
    for role in study.ROLES:
        rows = [e for e in teacher if e["role"] == role]
        fresh = [e for e in online if e["role"] == role]

        def batch(events, role=role):
            return prev.tensors(events, role, a.source, a.v6)

        t = batch(rows)
        model = prev.fit(t, "sets")
        info = {}
        for name in METHODS[:2]:
            data = [e for e in fresh if not e["rank"] or name == "stratified"]
            b = batch(data)
            net, step = prev.update(model, t, b, data)
            info[name] = {
                **step,
                **prev.save(a.root / name, "updated", role, net, b),
                "thirds": [sum(e["third"] == j for e in data) for j in range(3)],
                "actual_changes": sum(e["changed_set"] for e in data),
            }
        guards[role], info["risk"], result = fit_risk(
            role, rows + fresh, batch(rows + fresh), blocks
        )
        audit.extend(result)
        stats[role] = info
    cal.write(a.root / "risk_oof.csv", audit)
    cal.pin(a.root / "risk.json", guards)
    cal.pin(a.root / "training.json", stats)
    lock(a, create=True)
    print(stats)


if __name__ == "__main__":
    train(study.options())
