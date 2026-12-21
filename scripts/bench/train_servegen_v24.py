"""Centralized vector value estimation on interleaved P/D admissions."""

import numpy as np
import servegen_v24 as sim
import torch
import train_servegen_v23 as v23
from torch import nn

HEADS = ("e2e", "p99", "out_tps", "ttft", "repeat")
WEIGHTS = np.array([0.35, 0.25, 0.2, 0.15, 0.05])
DT = torch.float64


def credit(g, b, events):
    """Potential differences, measured in percentage points of paired UB."""
    times = np.array([e["t"] for e in events[1:]] + [np.inf])

    def progress(paths):
        elapsed = np.maximum(
            times[:, None] - np.array([p["arrival"] for p in paths]), 0
        )
        latency = np.minimum(elapsed, [p["e2e"] for p in paths])
        first = np.minimum(elapsed, [p["ttft"] for p in paths])
        busy = max(p["finish"] for p in paths) - paths[0]["arrival"]
        return np.column_stack(
            (
                latency.mean(1),
                np.percentile(latency, 99, axis=1),
                np.minimum(elapsed[:, 0], busy),
                first.mean(1),
            )
        )

    live, ref = progress(g), progress(b)
    scale = ref[-1].copy()
    scale[2] = live[-1, 2]
    potential = 100 * (ref - live) / scale
    costs = np.diff(potential, axis=0, prepend=np.zeros((1, 4)))
    seen = set()
    risk = []
    states = []
    last = {r: np.zeros(55) for r in sim.ROLES}
    stamp = {}
    for e in events:
        role = e["role"]
        x = np.asarray(e["x"])
        # Latest competing queues, age of each snapshot and prior deferrals only.
        last[role] = np.r_[x.mean(0), x.std(0), np.log1p(len(x))]
        stamp[role] = e["t"]
        states.append(
            np.concatenate(
                [
                    *last.values(),
                    [
                        float(role == "decode"),
                        len(seen) / 24,
                        *[
                            np.log1p(1000 * (e["t"] - stamp[r])) if r in stamp else -1
                            for r in sim.ROLES
                        ],
                    ],
                ]
            )
        )
        skipped = {
            (role, e["candidates"][i])
            for i in set(range(e["free"])) - set(e["selected"])
        }
        risk.append(-100 * len(skipped & seen) / len(g))
        seen.update(skipped)
    return np.column_stack((costs, risk)), np.array(states)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(114, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh()
        )
        self.heads = nn.ModuleDict({k: nn.Linear(32, 1) for k in HEADS})
        self.double()

    def forward(self, x):
        z = self.encoder(x)
        return torch.cat([head(z) for head in self.heads.values()], dim=1)


def targets(rewards, values, lam=0.95):
    future = np.zeros(5)
    adv = np.empty_like(values)
    for i in reversed(range(len(values))):
        adv[i] = rewards[i] + future - values[i]
        future = values[i] + lam * adv[i]
    return adv


def update_actor(actor, opt, events, advantages, policy=v23.policy):
    if not events:
        raise ValueError("missing on-policy competition for one pool")
    adv = torch.tensor(advantages, dtype=DT)
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    old = torch.tensor([e["logp"] for e in events], dtype=DT)
    before = nn.utils.parameters_to_vector(actor.parameters()).detach()

    def evaluate():
        return torch.stack([policy(actor, e) for e in events]).T[:2]

    for epoch in range(5):
        lp, entropy = evaluate()
        if epoch == 0:
            torch.testing.assert_close(lp, old, atol=1e-8, rtol=0)
        ratio = (lp - old).exp()
        loss = (
            -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            - 0.004 * entropy.mean()
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        lp, entropy = evaluate()
        diff = lp - old
        return {
            "events": len(events),
            "changes": sum(e["action"] for e in events),
            "kl": (diff.exp() - 1 - diff).mean().item(),
            "entropy": entropy.mean().item(),
            "delta": (nn.utils.parameters_to_vector(actor.parameters()) - before)
            .norm()
            .item(),
        }


def learn():
    torch.set_num_threads(1)
    torch.manual_seed(240)
    model = sim.initial()
    actors = {r: v23.reload(model[r]) for r in sim.ROLES}
    opts = {
        r: torch.optim.Adam(actor.parameters(), lr=0.005 if r == "prefill" else 0.0015)
        for r, actor in actors.items()
    }
    critic = Critic()
    optimizer = torch.optim.Adam(critic.parameters(), lr=0.004)
    reports = []
    write = sim.old.exp.cal.write
    for step in range(sim.STEPS):
        a, data = sim.run(step, {"joint": model})
        samples = []
        rows = []
        traces = []
        for row, g, b, ev in sim.episodes(a, data, "joint", True):
            rows.append(row)
            if not ev:
                continue
            rewards, states = credit(g, b, ev)
            np.testing.assert_allclose(
                rewards.sum(0)[:4],
                [row[k + "_pct"] * (1 if k == "out_tps" else -1) for k in HEADS[:4]],
                atol=1e-8,
            )
            values = critic(torch.from_numpy(states)).detach().numpy()
            advantages = targets(rewards, values) @ WEIGHTS
            returns = rewards[::-1].cumsum(0)[::-1]
            for i, e in enumerate(ev):
                samples.append((e, states[i], advantages[i], returns[i]))
                traces.append(
                    {
                        "client": row["client"],
                        "window": row["window"],
                        "role": e["role"],
                        "t": e["t"],
                        "terminal": i == len(ev) - 1,
                        "reward": rewards[i].tolist(),
                        "prediction": values[i].tolist(),
                        "target": returns[i].tolist(),
                    }
                )
        sim.pin(a.root / "credit.json", traces)
        write(a.root / "cells.csv", rows)
        events, states, adv, returns = zip(*samples, strict=True)
        x = torch.from_numpy(np.stack(states))
        y = torch.from_numpy(np.stack(returns))

        def errors(x=x, y=y):
            return (critic(x).detach() - y).abs().mean(0).tolist()

        pre = errors()
        for _ in range(30):
            loss = nn.functional.smooth_l1_loss(critic(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        post = errors()
        sim.pin(
            a.root / "critic.json",
            {k: v.tolist() for k, v in critic.state_dict().items()},
        )
        for role, actor in actors.items():
            idx = [i for i, e in enumerate(events) if e["role"] == role]
            report = update_actor(
                actor, opts[role], [events[i] for i in idx], [adv[i] for i in idx]
            )
            model[role] = actor.export()
            reports.append(
                dict(
                    step=step,
                    role=role,
                    **report,
                    **{"before_" + k: v for k, v in zip(HEADS, pre, strict=True)},
                    **{"after_" + k: v for k, v in zip(HEADS, post, strict=True)},
                )
            )
            print(reports[-1], flush=True)
        sim.pin(a.root / "updated.json", model)
        write(sim.ROOT / "updates.csv", reports)


if __name__ == "__main__":
    learn()
