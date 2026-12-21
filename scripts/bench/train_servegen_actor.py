"""Fit independent batch actors, then update them with paired on-policy returns."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import servegen_actor as study
import servegen_calibration as cal
import servegen_heads as heads
import torch
from batch_actor import BATCH_FEATURES, BatchPolicy
from phase_gate import ACTIONS, ACTOR_FEATURES, ROLES
from servegen_actor import lock
from torch import nn
from torch.nn import functional as F

KL_LIMIT = 0.02
METHODS = study.METHODS


class Actor(nn.Module):
    """Regularized direct log odds with a small nonlinear residual."""

    def __init__(self, x, full=True):
        super().__init__()
        n = len(ACTOR_FEATURES)
        std = x.std(0, unbiased=False)
        mask = (std > 1e-6).to(x)
        if not full:
            mask[-len(BATCH_FEATURES) :] = 0
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", std.clamp_min(0.1))
        self.register_buffer("mask", mask)
        self.direct = nn.Linear(n, 1)
        self.hidden = nn.Linear(n, 8)
        self.out = nn.Linear(8, 1, bias=False)
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)
        nn.init.zeros_(self.out.weight)
        self.double()

    def forward(self, x):
        z = ((x - self.center) / self.scale).clamp(-3, 3) * self.mask
        return (self.direct(z) + self.out(self.hidden(z).tanh())).squeeze(-1)


def tensors(rows):
    x = torch.tensor([r["state"]["features"] for r in rows], dtype=torch.float64)
    g = torch.tensor(
        [
            r["delta_shortest"] / max(0.1, (abs(r["reward"]) + abs(r["alternate"])) / 2)
            for r in rows
        ],
        dtype=torch.float64,
    )
    # Both actions were rolled out. Treat numerical ties symmetrically.
    g[torch.tensor([abs(r["delta_shortest"]) <= 1e-8 for r in rows])] = 0.0
    if not torch.isfinite(x).all() or not torch.isfinite(g).all():
        raise ValueError("invalid actor observations or returns")
    return x, g


def imitation(actor, x, gain):
    w = gain.abs().clamp_max(0.05).sqrt()
    labels = 0.5 + 0.4 * gain.sign()
    bce = F.binary_cross_entropy_with_logits(actor(x), labels, reduction="none")
    return (w * bce).sum() / w.sum().clamp_min(1e-12)


def fit(rows, full=True):
    x, gain = tensors(rows)
    if not gain.any():
        raise ValueError("no teacher preference")
    torch.manual_seed(27)
    actor = Actor(x, full)
    opt = torch.optim.Adam(actor.parameters(), lr=0.02)
    for _ in range(100):
        loss = imitation(actor, x, gain)
        loss = loss + 0.015 * sum(p.square().sum() for p in actor.parameters())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return actor


def kl(old, new):
    # KL(Bernoulli(sigmoid(old)) || Bernoulli(sigmoid(new))).
    return (F.softplus(new) - F.softplus(old) - old.sigmoid() * (new - old)).mean()


def improve(actor, teacher, online):
    """Exact two-action conditional expectation at the sampled states."""
    model = deepcopy(actor)
    x, g = tensors(online)
    xt, gt = tensors(teacher)
    with torch.no_grad():
        old, anchor = actor(x), actor(xt)
        signs = torch.tensor([2 * r["state"]["action"] - 1 for r in online])
        logged = torch.tensor([r["state"]["logp"] for r in online], dtype=torch.float64)
        torch.testing.assert_close(
            F.logsigmoid(signs * old), logged, rtol=1e-8, atol=1e-9
        )
    weight = g.clamp(-0.05, 0.05)
    weight = weight / weight.abs().sum().clamp_min(1e-12)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    steps = 0
    for _ in range(20 if g.any() else 0):
        prev = deepcopy(model.state_dict())
        z = model(x)
        # Full counterfactual action values remove the need for a sampled
        # action ratio. No prediction targets enter the inference state.
        loss = -(weight * (z.sigmoid() - old.sigmoid())).sum() + 0.25 * imitation(
            model, xt, gt
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            if max(kl(old, model(x)), kl(anchor, model(xt))) > KL_LIMIT:
                model.load_state_dict(prev)
                break
        steps += 1
    with torch.no_grad():
        new = model(x)
        return model, {
            "steps": steps,
            "kl": kl(old, new).item(),
            "teacher_kl": kl(anchor, model(xt)).item(),
            "switches": int(((new > 0) != (old > 0)).sum()),
            "paired_objective_gain": float(weight @ (new.sigmoid() - old.sigmoid())),
        }


def export(model, folder, role, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (role + ".npz")
    arrays = {k: v.numpy() for k, v in model.state_dict().items()}
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            for k, v in arrays.items():
                np.testing.assert_array_equal(
                    f[k], v, err_msg="model changed, choose a fresh directory"
                )
    else:
        np.savez(path, features=ACTOR_FEATURES, actions=ACTIONS, role=role, **arrays)
    runtime = BatchPolicy(path.read_bytes(), ACTOR_FEATURES, role)
    x, _ = tensors(rows)
    with torch.no_grad():
        np.testing.assert_allclose(
            [runtime.logit(s) for s in x.numpy()],
            model(x).numpy(),
            atol=1e-10,
            rtol=1e-9,
        )


def read_rows(root, source, split):
    if split not in ("teacher", "online"):
        raise ValueError("no validation training")
    rows = json.loads((root / (split + "_map.json")).read_text())
    allow = cal.blocks(cal.prepare(source, split))
    keys = [(r["dataset"], r["role"], r["index"]) for r in rows]
    if len(keys) != len(set(keys)) or any(
        d not in allow or role not in ROLES for d, role, i in keys
    ):
        raise ValueError("foreign or duplicate training example")
    return {role: [r for r in rows if r["role"] == role] for role in ROLES}


def summarize(rows, actor):
    x, g = tensors(rows)
    pick = actor(x).detach() > 0
    delta = torch.tensor([r["delta_shortest"] for r in rows], dtype=torch.float64)
    regret = delta.clamp_min(0) - pick.double() * delta
    return {
        "events": len(rows),
        "informative": int(g.count_nonzero()),
        "changed_set": sum(r["changed_set"] for r in rows),
        "prefer_short": int((g > 0).sum()),
        "choose_short": int(pick.sum()),
        "correct": int(((g > 0) == pick)[g != 0].sum()),
        "mean_regret": float(regret.mean()),
        "always_short_regret": float((-delta).clamp_min(0).mean()),
        "always_arrival_regret": float(delta.clamp_min(0).mean()),
    }


def crossfit(teacher):
    """Hold out both load levels together. The V6 continuation stays fixed."""
    scores = []
    for role, rows in teacher.items():
        clients = [r["dataset"].rsplit("_", 1)[0] for r in rows]
        for client in sorted(set(clients)):
            train = [e for c, e in zip(clients, rows) if c != client]
            held = [e for c, e in zip(clients, rows) if c == client]
            x, _ = tensors(held)
            actions = {
                "shortest": [1] * len(held),
                "split_bc": [e["state"]["action"] for e in held],
                "pair_only": (fit(train, False)(x) > 0).tolist(),
                "teacher_actor": (fit(train)(x) > 0).tolist(),
            }
            for name, choices in actions.items():
                loss = [
                    max(r["delta_shortest"], 0.0) - int(a) * r["delta_shortest"]
                    for r, a in zip(held, choices, strict=True)
                ]
                scores.append(
                    {
                        "role": role,
                        "client": client,
                        "policy": name,
                        "events": len(held),
                        "total_regret": sum(loss),
                    }
                )
    return scores


def train(root, source, previous, stage):
    torch.set_num_threads(1)
    heads.freeze(previous, source)
    teacher = read_rows(root, source, "teacher")
    if stage == "online":
        lock(root, previous, "teacher")
        online = read_rows(root, source, "online")
    stats = {}
    for role, rows in teacher.items():
        model = fit(rows)
        if stage == "teacher":
            thin = fit(rows, False)
            export(thin, root / "pair_only", role, rows)
            export(model, root / "teacher_actor", role, rows)
            stats[role] = {
                "pair_only": summarize(rows, thin),
                "teacher_actor": summarize(rows, model),
            }
        else:
            export(model, root / "teacher_actor", role, rows)
            fresh = online[role]
            updated, stats[role] = improve(model, rows, fresh)
            export(updated, root / "online_actor", role, rows + fresh)
            stats[role].update(
                pair_only=summarize(fresh, fit(rows, False)),
                before=summarize(fresh, model),
                after=summarize(fresh, updated),
            )
    cal.pin(root / (stage + "_training.json"), stats)
    if stage == "teacher":
        cal.write(root / "crossfit.csv", crossfit(teacher))
    lock(root, previous, stage, create=True)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--previous", type=Path, default=heads.ROOT)
    p.add_argument("stage", choices=("teacher", "online"))
    args = p.parse_args()
    train(
        args.root.resolve(), args.source.resolve(), args.previous.resolve(), args.stage
    )
