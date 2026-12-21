"""ServeGen-only constrained paired policy improvement for P, D and colocated actors."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import servegen_calibration as cal
import servegen_data as sg
import servegen_v9 as study
import torch
import train_servegen_v8 as prev
import train_servegen_v9 as v9
from residual_actor import (
    JOINT_FEATURES,
    MARGIN,
    RISK_COSTS,
    changes_admission,
    joint_features,
)
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from torch.nn import functional as F

ROOT = study.ROOT.with_name("servegen_v10")
METHODS = ("plain", "joint")
THRESHOLDS = (1.0, 5.0, 5.0)
FRACTIONS = {"prefill": 0.85, "decode": 0.75, "colocated": 0.65}
STARTS = (1000, 1500)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--bench", type=Path, default=ROOT.parent)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--stage", choices=("external", "validation", "all"), default="all")
    a = p.parse_args()
    a.root = a.root.resolve()
    a.bench = a.bench.resolve()
    for k in (6, 7, 8, 9):
        setattr(a, f"v{k}", a.bench / f"servegen_v{k}")
    a.source = a.bench / "servegen_v5"
    return a


def previous(a):
    b = deepcopy(a)
    b.root = a.v9
    return b


def fit_softmax(x, labels):
    mu = x.mean(0)
    sd = x.std(0).clip(min=0.1)
    z = np.column_stack((np.ones(len(x)), (x - mu) / sd))
    onehot = np.eye(8)[labels]
    reg = np.full(z.shape[1], 5.0)
    reg[0] = 0.2

    def obj(vec):
        w = vec.reshape(8, -1)
        logits = z @ w.T
        loss = (logsumexp(logits, axis=1) - (onehot * logits).sum(1)).sum() + 0.5 * (
            w**2 * reg
        ).sum()
        grad = (softmax(logits, axis=1) - onehot).T @ z + w * reg
        return loss, grad.ravel()

    fit = minimize(obj, np.zeros(8 * z.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.x.reshape(8, -1).copy()
    w[:, 1:] /= sd
    w[:, 0] -= w[:, 1:] @ mu
    return w


def crossfit(x, labels, clients):
    estimates = np.empty((len(x), 8))
    prior = np.empty_like(estimates)
    for c in np.unique(clients):
        mask = clients != c
        w = fit_softmax(x[mask], labels[mask])
        estimates[~mask] = softmax(x[~mask] @ w[:, 1:].T + w[:, 0], axis=1)
        prior[~mask] = np.bincount(labels[mask], minlength=8) / mask.sum()
    return estimates, prior


def harm(gains, scale):
    # Negative gains in the original reward units become physical increases/losses.
    return -np.asarray(gains) * [1000 * scale / 3, 2000 * scale, 2000]


def risks(role, data, batch, blocks):
    (state, _, _), y = batch
    x, labels, clients, audit = [], [], [], []
    for r, s, target in zip(data, state, y, strict=True):
        ds = r["dataset"]
        b = blocks[ds]
        scale = np.mean(
            [(q["input_tokens"] + q["output_tokens"]) / 250 for q in b["rows"]]
        )
        loss = harm(target.numpy(), scale)
        code = int((loss > THRESHOLDS) @ [1, 2, 4])
        step = r["state"]
        x.append(joint_features(step["features"], step["items"], int(s[-1])))
        clients.append(ds.split("_")[2])
        labels.append(code)
        audit.append(
            {
                "role": role,
                "dataset": ds,
                "index": r["index"],
                "label": code,
                "mean_ms": loss[0],
                "p99_ms": loss[1],
                "throughput_loss": loss[2],
            }
        )
    x = np.asarray(x)
    labels = np.asarray(labels)
    oof, prior = crossfit(x, labels, np.asarray(clients))
    true = RISK_COSTS[labels]
    pred = oof @ RISK_COSTS
    for r, probs in zip(audit, oof, strict=True):
        r.update({f"p{i}": p for i, p in enumerate(probs)})
    stats = {
        "n": len(x),
        "harm": true.sum(0).tolist(),
        "brier": ((pred - true) ** 2).mean(0).tolist(),
        "prior_brier": ((prior @ RISK_COSTS - true) ** 2).mean(0).tolist(),
    }
    return (
        fit_softmax(x, labels),
        torch.from_numpy(pred),
        torch.from_numpy(true),
        audit,
        stats,
    )


def eligible(role, events):
    return torch.tensor(
        [role == "prefill" or changes_admission(e["state"]["items"]) for e in events]
    )


def enforce_budget(logits, pred, cost, budget, dual):
    """Finish dual ascent with the actor fixed. All costs are nonnegative."""
    for _ in range(1000):
        p = (logits - pred @ dual).sigmoid()
        excess = (p[:, None] * cost).mean(0) - budget
        if float(excess.max()) <= 1e-6:
            return dual
        dual = dual + 10 * excess.clamp_min(0.0)
    raise ValueError("training risk budget did not converge")


def improve(model, teacher, online, events, role, pred, true, limits):
    # Exact two-action expectation on logged states. Recompute behavior scores first.
    net = deepcopy(model)
    x, y = online
    mask = eligible(role, events)
    if not mask.any():
        raise ValueError("empty action support")
    with torch.no_grad():
        ref = model(*x)
        old = ref[:, 0] - MARGIN
        anchor = model(*teacher[0])[:, 0] - MARGIN
        sign = torch.tensor(
            [
                1 if r["state"]["action"] != r["state"]["base_action"] else -1
                for r in events
            ]
        )
        logp = torch.tensor([r["state"]["logp"] for r in events], dtype=torch.float64)
        torch.testing.assert_close(F.logsigmoid(old * sign), logp, rtol=1e-8, atol=1e-9)
        # Keep all three signed returns, including throughput gains from long jobs.
        utility = (y.sum(1) / 0.025).tanh()
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    constrained = limits is not None
    budget = torch.tensor(limits if constrained else [0.0] * 4, dtype=y.dtype)
    dual = torch.zeros_like(budget)
    cost = 0.5 * (pred + true)
    for _ in range(40):
        z = net(*x)
        logits = z[:, 0] - MARGIN - pred @ dual
        p = logits[mask].sigmoid()
        expected = (p[:, None] * cost[mask]).mean(0)
        loss = (
            -(p * utility[mask]).mean()
            + dual @ (expected - budget)
            + 0.5 * prev.critic_loss(z, y)
            + 0.25 * prev.teacher_loss(net, teacher)
            + prev.kl(old, logits)
            + 0.5 * prev.kl(anchor, net(*teacher[0])[:, 0] - MARGIN)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if constrained:
            dual = (dual + 0.65 * (expected.detach() - budget)).clamp(0.0, 3.0)
    with torch.no_grad():
        z = net(*x)
        if constrained:
            dual = enforce_budget(
                z[mask, 0] - MARGIN, pred[mask], cost[mask], budget, dual
            )
        adjusted = z[:, 0] - MARGIN - pred @ dual
        pick = (adjusted > 0) & (z[:, 1:].sum(1) > 0) & mask
        return (
            net,
            dual.tolist(),
            {
                "eligible": int(mask.sum()),
                "overrides": int(pick.sum()),
                "behavior_kl": float(prev.kl(old, adjusted)),
                "cost": (adjusted[mask].sigmoid()[:, None] * cost[mask])
                .mean(0)
                .tolist(),
            },
        )


def weight(a, method, role):
    return a.root / method / "updated" / (role + ".npz")


def lock(a, create=False):
    v9.lock(previous(a))
    files = [weight(a, m, r) for m in METHODS for r in prev.ROLES]
    files.extend(a.root / n for n in ("constraints.json", "training.json", "oof.csv"))
    path = a.root / "frozen.json"
    if not create and not path.is_file():
        raise ValueError("train and freeze first")
    cal.pin(
        path,
        {
            "training_source": sg.sha(a.v9 / "frozen.json"),
            "thresholds": THRESHOLDS,
            "fractions": FRACTIONS,
            "starts": STARTS,
            "files": {str(f.relative_to(a.root)): sg.sha(f) for f in files},
        },
    )


def config(a, sc, method):
    if method == "risk":
        return v9.config(previous(a), sc, "risk")
    if method == "updated":
        return prev.config(a.v8, a.source, a.v6, sc, "updated")
    if method not in METHODS:
        raise ValueError("unknown model")
    cfg = prev.config(a.v8, a.source, a.v6, sc, "updated")
    guards = json.loads((a.root / "constraints.json").read_text())[method]
    files = cfg["phase_gate"]["batch_actor"]["residual"]
    for role in files:
        path = weight(a, method, role)
        files[role] = {"path": str(path), "sha256": sg.sha(path), "guard": guards[role]}
    return cfg


def train(a):
    torch.set_num_threads(1)
    v9.lock(previous(a))
    teacher = prev.rows(a.v8, a.source, "teacher")
    online = v9.strata(previous(a)) + [
        e for e in prev.rows(a.v8, a.source, "online") if e["role"] == "prefill"
    ]
    blocks = {
        **cal.blocks(cal.prepare(a.source, "teacher")),
        **cal.blocks(prev.windows(a.v8, "online")),
    }
    specs = {m: {} for m in METHODS}
    audit = []
    stats = {}
    for role in prev.ROLES:
        rows = [r for r in teacher if r["role"] == role]
        events = [r for r in online if r["role"] == role]

        def batch(data, role=role):
            return prev.tensors(data, role, a.source, a.v6)

        t, b = batch(rows), batch(events)
        model = prev.fit(t, "sets")
        coef, pred, true, records, summary = risks(
            role, rows + events, batch(rows + events), blocks
        )
        stats[role] = summary
        audit.extend(records)
        for m in METHODS:
            net, dual, info = improve(
                model,
                t,
                b,
                events,
                role,
                pred[len(rows) :],
                true[len(rows) :],
                stats[role].get("budget"),
            )
            prev.save(a.root / m, "updated", role, net, b)
            specs[m][role] = {
                "mode": "joint",
                "role": role,
                "features": JOINT_FEATURES,
                "dual": dual,
                "coef": coef.tolist(),
            }
            stats[role][m] = {**info, "dual": dual}
            if m == "plain":
                stats[role]["budget"] = [
                    FRACTIONS[role] * cost for cost in info["cost"]
                ]
    cal.write(a.root / "oof.csv", audit)
    cal.pin(a.root / "constraints.json", specs)
    cal.pin(a.root / "training.json", stats)
    lock(a, create=True)
    print(stats)


if __name__ == "__main__":
    train(options())
