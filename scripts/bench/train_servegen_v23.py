"""Direct neural admission with paired teacher ranking and on-policy PPO."""

import argparse

import numpy as np
import servegen_v23 as sim
import torch
from torch import nn
from torch.nn import functional as F

from src.serving.schedule.policy import neural_rank as rank

ROOT = sim.ROOT
pin = sim.exp.cal.pin
PPO = ("scratch", "warm")


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(rank.DIM, 24, dtype=torch.float64)
        self.hidden = nn.Linear(24, 16, dtype=torch.float64)
        self.head = nn.Linear(16, 2, dtype=torch.float64)

    def forward(self, x):
        h = self.head(self.hidden(self.encoder(x).tanh()).tanh())
        return h[..., 0], h[..., 1].mean(-1)

    def export(self):
        return {
            "kind": "neural_rank",
            **{name: w.tolist() for name, w in self.state_dict().items()},
        }


def utility(d):
    excess = max(0, d["p99_pct"] - 1) + max(0, -1 - d["out_tps_pct"])
    return d["gain"] - 0.02 * (excess > 0) - 0.002 * excess


def teacher():
    x = []
    gain = []
    for r, meta in sim.upper.study.small("teacher"):
        for b, h in zip(r["items"], meta, strict=True):
            for i, event in enumerate(b["events"]):
                o = event["obs"]
                x.append(
                    np.stack(
                        [
                            rank.features(
                                o[key],
                                j,
                                o["free"],
                                o["waiting"],
                                o["running"],
                                o["kv"],
                                h["history"],
                            )
                            for j, key in zip(
                                event["pair"], ("old", "new"), strict=True
                            )
                        ]
                    )
                )
                gain.append(
                    utility(b["arms"][sim.prev.fit.train.MENU[i + 1]]["marginal"])
                )
    if len(x) != 242:
        raise ValueError("incomplete paired teacher map")
    return torch.from_numpy(np.stack(x)), torch.tensor(gain, dtype=torch.float64)


def bc_loss(actor, batch):
    x, g = batch
    logits, _ = actor(x)
    weights = (g.abs() / 0.005).clamp(0.05, 3.0)
    target = (g > 0).long()
    return (
        weights * F.cross_entropy(logits, target, reduction="none")
    ).sum() / weights.sum()


def initialize():
    torch.set_num_threads(1)
    torch.manual_seed(230)
    actor = ActorCritic()
    random_state = actor.export()
    batch = teacher()
    opt = torch.optim.Adam(actor.parameters(), lr=0.01)
    for _ in range(100):
        loss = bc_loss(actor, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(
        "teacher",
        len(batch[1]),
        int((batch[1] > 0).sum()),
        float(loss.detach()),
        flush=True,
    )
    return batch, {"warm": actor.export(), "scratch": random_state}


def rollout(step, models, workers):
    a, cases = sim.grid(step, workers)
    jobs = []
    for name, model in models.items():
        pin(a.root / name / "actor.json", model)
        for c, w in cases.items():
            jobs.append((c, dict(w, explore=step >= 0), name))
    sim.launch(a, jobs, sim.stream, min_updates=2)
    return a, cases


def reload(model):
    actor = ActorCritic()
    actor.load_state_dict(
        {k: torch.tensor(model[k], dtype=torch.float64) for k in actor.state_dict()}
    )
    return actor


def policy(actor, event):
    logits, value = actor(torch.tensor(event["x"], dtype=torch.float64))
    ids = list(range(len(logits)))
    logp = entropy = 0
    for item in event["selected"]:
        lp = F.log_softmax(logits[ids], dim=0)
        logp = logp + lp[ids.index(item)]
        entropy = entropy - (lp.exp() * lp).sum()
        ids.remove(item)
    return torch.stack((logp, entropy, value))


def gae(events, terminal, lam=0.95):
    """Undiscounted drained burst with a terminal utility and no bootstrap."""
    next_value = adv = 0.0
    result = []
    for i, e in enumerate(reversed(events)):
        reward = terminal if i == 0 else 0.0
        adv = reward + next_value - e["value"] + lam * adv
        next_value = e["value"]
        result.append((adv, adv + next_value))
    return result[::-1]


def update(actor, optimizer, episodes, anchor, coef):
    samples = []
    for d, ev in episodes:
        terminal = float(np.clip(utility(d) / 0.02, -5, 5))
        samples.extend(zip(ev, gae(ev, terminal), strict=True))
    if not samples:
        raise ValueError("empty on-policy batch")
    events, targets = zip(*samples, strict=True)
    adv, returns = torch.tensor(targets, dtype=torch.float64).T
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    old = torch.tensor([e["logp"] for e in events], dtype=torch.float64)
    before = [p.detach().clone() for p in actor.parameters()]
    for epoch in range(6):
        logp, entropy, value = torch.stack([policy(actor, e) for e in events]).T
        if epoch == 0:
            torch.testing.assert_close(old, logp, atol=1e-8, rtol=0)
            torch.testing.assert_close(
                value,
                torch.tensor([e["value"] for e in events], dtype=torch.float64),
                atol=1e-8,
                rtol=0,
            )
        ratio = (logp - old).exp()
        actor_loss = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
        value_loss = F.smooth_l1_loss(value, returns)
        loss = actor_loss + 0.25 * value_loss - 0.01 * entropy.mean()
        if coef:
            loss = loss + coef * bc_loss(actor, anchor)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        lp, ent, _ = torch.stack([policy(actor, e) for e in events]).T
        diff = lp - old
        delta = sum(
            (p - b).square().sum()
            for p, b in zip(actor.parameters(), before, strict=True)
        ).sqrt()
    return {
        "events": len(events),
        "changes": sum(e["action"] for e in events),
        "mean_entropy": ent.mean().item(),
        "weight_delta": delta.item(),
        "approx_kl": (diff.exp() - 1 - diff).mean().item(),
        "anchor": coef,
        "clipped_fraction": (diff.exp().sub(1).abs() > 0.2).double().mean().item(),
    }


def learn(workers):
    anchor, models = initialize()
    actors = {name: reload(m) for name, m in models.items()}
    optim = {k: torch.optim.Adam(v.parameters(), lr=0.002) for k, v in actors.items()}
    pin(ROOT / "validation" / "bc" / "actor.json", models["warm"])
    updates = []
    for step in range(len(sim.TRAIN)):
        a, data = rollout(step, models, workers)
        cells = []
        for name in PPO:
            episodes = [
                p for c, w in data.items() for p in sim.paired(a, c, w, name, True)
            ]
            coef = 0.1 / (step + 1) if name == "warm" else 0.0
            report = update(actors[name], optim[name], episodes, anchor, coef)
            models[name] = actors[name].export()
            pin(a.root / name / "updated.json", models[name])
            report.update(
                method=name,
                step=step,
                utility=np.mean([utility(d) for d, _ in episodes]),
            )
            print(report, flush=True)
            updates.append(report)
            cells.extend([d for d, _ in episodes])
        sim.exp.cal.write(a.root / "cells.csv", cells)
        sim.exp.cal.write(ROOT / "updates.csv", updates)
    for name, m in models.items():
        pin(ROOT / "validation" / name / "actor.json", m)
    return models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    learn(a.workers)
