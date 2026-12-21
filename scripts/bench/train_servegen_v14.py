"""Backward induction on teacher trees, then a paired on-policy PPO update."""

import json

import audit_servegen_v14 as audit
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

t, exp, actor = audit.t, audit.exp, audit.actor
torch.set_num_threads(1)
SCALE = 0.02
TEMP = 0.7
KEYS = ("w1", "b1", "w2", "b2")


def backward(states, outcomes):
    # A teacher sees complete branches. The deployed model sees only a prefix.
    rows = []
    future = t.WAIT
    for k in reversed(range(len(states))):
        arms = [future, *[(k, n) for n in range(1, len(states[k]["prompt"]))]]
        y = []
        for arm in arms:
            r = outcomes[arm]
            y.append(
                [
                    audit.utility(r) / SCALE,
                    r["e2e_pct"] / 2,
                    r["p99_pct"] / 4,
                    r["out_tps_pct"] / 4,
                ]
            )
        rows.append({"obs": states[k], "wait_target": future, "targets": y})
        future = arms[max(range(len(y)), key=lambda i: y[i][0])]
    return rows[::-1]


def init(x):
    torch.manual_seed(1401)
    d = x.shape[1]
    return {
        "center": x.mean(axis=0).tolist(),
        "scale": x.std(axis=0).clip(0.05).tolist(),
        "temperature": TEMP,
        "margin": 0.0,
        "w1": (torch.randn(d, 16, dtype=torch.float64) / np.sqrt(d)).tolist(),
        "b1": [0.0] * 16,
        "w2": (torch.randn(16, 4, dtype=torch.float64) * 0.05).tolist(),
        "b2": [0.0] * 4,
    }


def weights(model):
    return [nn.Parameter(torch.tensor(model[k], dtype=torch.float64)) for k in KEYS]


def export(model, params):
    return dict(
        model, **{k: p.detach().tolist() for k, p in zip(KEYS, params, strict=True)}
    )


def batch(xs, model):
    x = np.zeros((len(xs), 4, len(model["center"])))
    mask = np.zeros((len(xs), 4), dtype=bool)
    for i, r in enumerate(xs):
        x[i, : len(r)] = np.clip((r - model["center"]) / model["scale"], -4, 4)
        mask[i, : len(r)] = True
    return torch.from_numpy(x), torch.from_numpy(mask)


def forward(x, mask, params):
    w1, b1, w2, b2 = params
    outputs = torch.tanh(x @ w1 + b1) @ w2 + b2
    logits = outputs[:, :, 0].masked_fill(~mask, -1e6) / TEMP
    return outputs, F.log_softmax(logits, dim=1)


def fit(samples):
    model = init(np.vstack([x for x, _, _ in samples]))
    params = weights(model)
    x, mask = batch([r[0] for r in samples], model)
    y = torch.zeros((*mask.shape, 4), dtype=torch.float64)
    w = torch.tensor([r[2] for r in samples], dtype=torch.float64)
    w = w / w.sum()
    for i, (_, target, _) in enumerate(samples):
        y[i, : len(target)] = torch.tensor(target, dtype=torch.float64).clamp(-5, 5)
    target_probs = F.softmax(y[:, :, 0].masked_fill(~mask, -1e6) / TEMP, dim=1)
    opt = torch.optim.AdamW(params, lr=0.008, weight_decay=0.02)
    for _ in range(90):
        out, lp = forward(x, mask, params)
        losses = F.smooth_l1_loss(out, y, reduction="none")
        reg = (losses[:, :, 0] + 0.2 * losses[:, :, 1:].sum(dim=2)) * mask
        loss = (
            w
            * (reg.sum(dim=1) / mask.sum(dim=1) - 0.5 * (target_probs * lp).sum(dim=1))
        ).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return export(model, params)


def teacher(a):
    data = exp.prepare(a)
    profiles = audit.profiles(a, data)
    samples = []
    table = []
    for c, l, obs, outcomes in audit.cases(a, data, "teacher"):
        rows = backward(obs, outcomes)
        for r in rows:
            samples.append(
                (actor.features(r["obs"], profiles[c]), r["targets"], 1 / len(rows))
            )
        table.append(
            {
                "client": c,
                "level": l,
                "profile": profiles[c],
                "events": rows,
                "arms": [
                    dict(index=k, defer=count, **s)
                    for (k, count), s in outcomes.items()
                ],
            }
        )
    exp.cal.pin(a.root / "teacher_map.json", table)
    model = fit(samples)
    model["source"] = exp.sg.sha(a.root / "teacher_map.json")
    exp.cal.pin(a.root / "teacher.json", model)
    print("teacher", len(samples), len(table))


def rollout(a):
    transitions = []
    traces = []
    for c, w in audit.live.additional(a).items():
        if w["split"] != "online":
            continue
        ref = audit.long_run(a, c, w, "SA")
        profile = audit.live.policy(a, c, "rollout")["profile"]
        for j, g, obs, (idx, n), events in audit.paired(a, c, w, "rollout", ref):
            arms = {t.WAIT: ref[0][j], (idx, n): g}
            effect = audit.effects(arms)[idx, n]
            reward = audit.utility(effect)
            traces.append(
                dict(
                    client=c,
                    window=j,
                    event=idx,
                    defer=n,
                    steps=len(events),
                    utility=reward,
                    **effect,
                )
            )
            for state, e in zip(obs, events, strict=True):
                transitions.append(
                    (
                        actor.features(state, profile),
                        e["action"],
                        e["logp"],
                        reward / SCALE,
                    )
                )
    exp.cal.write(a.root / "rollout_returns.csv", traces)
    return transitions


def ppo(a):
    model = json.loads((a.root / "teacher.json").read_text())
    if model["source"] != exp.sg.sha(a.root / "teacher_map.json"):
        raise ValueError("stale teacher")
    samples = rollout(a)
    params = weights(model)
    x, mask = batch([r[0] for r in samples], model)
    actions = torch.tensor([r[1] for r in samples])
    ii = torch.arange(len(samples))
    returns = torch.tensor([r[3] for r in samples], dtype=torch.float64)
    with torch.no_grad():
        initial, prior = forward(x, mask, params)
        taken = prior[ii, actions]
        np.testing.assert_allclose(
            taken.numpy(), [r[2] for r in samples], rtol=1e-8, atol=1e-8
        )
        # State-only control variate. All WAIT transitions receive the same
        # final paired return as the intervention they led to, without discount.
        advantage = returns - (initial[:, :, 0] * prior.exp()).sum(dim=1)
        advantage = advantage.clamp(-5, 5)
    opt = torch.optim.Adam(params, lr=0.002)
    history = []
    for epoch in range(8):
        _, lp = forward(x, mask, params)
        ratio = (lp[ii, actions] - taken).exp()
        pg = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
        kl = (prior.exp() * (prior - lp)).sum(dim=1).mean()
        loss = -pg + 0.1 * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        saved = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():
            _, after = forward(x, mask, params)
            divergence = (prior.exp() * (prior - after)).sum(dim=1).mean().item()
            accepted = divergence <= 0.02
            history.append(
                {
                    "epoch": epoch + 1,
                    "kl": divergence,
                    "accepted": accepted,
                    "transitions": len(samples),
                    "changed": int((after.argmax(dim=1) != prior.argmax(dim=1)).sum()),
                }
            )
            if not accepted:
                for p, v in zip(params, saved, strict=True):
                    p.copy_(v)
                break
    exp.cal.write(a.root / "ppo.csv", history)
    out = export(model, params)
    out["source"] = exp.sg.sha(a.root / "teacher.json")
    exp.cal.pin(a.root / "ppo.json", out)
    print(history)


if __name__ == "__main__":
    a = t.options()
    if a.clients:
        raise ValueError("training requires all clients")
    if a.methods == "ppo":
        ppo(a)
    else:
        teacher(a)
