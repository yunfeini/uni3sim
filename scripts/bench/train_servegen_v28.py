"""Risk-specific pairwise teachers and deep PPO with conditional KL anchoring."""

import json
from copy import deepcopy

import numpy as np
import servegen_v28 as study
import torch
import train_servegen_v27 as prior
from torch import nn

root = study.root
sim = study.prev
ppo = prior.prev
dt = ppo.DT


class Actor(ppo.Actor):
    def __init__(self, role, base):
        super().__init__(base)
        self.role = role
        self.risk = nn.Sequential(
            nn.Linear(48, 16), nn.Tanh(), nn.Linear(16, 3, bias=False), nn.Tanh()
        ).to(dt)
        self.mix = torch.tensor([0.36, 0.42, 0.22], dtype=dt)
        self.residual.requires_grad_(False)

    def score(self, x):
        f = sim.rank.features(x.detach().numpy(), self.role)
        score, value = self.base(x[:, :27])
        return score + self.risk(torch.from_numpy(f)) @ self.mix, value

    def export(self):
        return dict(
            super().export(),
            role=self.role,
            risk={k: v.tolist() for k, v in self.risk.state_dict().items()},
            mix=self.mix.tolist(),
        )


def disagreements(e):
    x = sim.rank.features(np.asarray(e["x"]), e["role"])
    ids = list(range(len(x)))
    for i in e["selected"]:
        for j in ids[: ids.index(i)]:
            yield x[i], x[j]
        ids.remove(i)


def dataset(cells, branches):
    data = {r: [] for r in study.roles}

    def add(events, r, diff, weight):
        pairs = [pair for e in events if e["role"] == r for pair in disagreements(e)]
        for left, right in pairs:
            data[r].append((left, right, np.tanh(diff / 4), weight / len(pairs)))

    for _, _, r, _, diff, main in study.contrasts(cells):
        add(main[-1], r, diff, 1.0)
    for b in branches:
        event = cells[b["client"], 2][b["arm"]][-1][b["event"]]
        if event["role"] != b["role"]:
            raise ValueError("mismatched intervention")
        add([event], b["role"], np.array([b[k] for k in study.keys]), 2.0)
    return data


def distill(actors):
    data = dataset(study.teachers(), json.loads((root / "branches.json").read_text()))
    stats = []
    for r, a in actors.items():
        x, y, target, w = [
            torch.tensor(np.array(t), dtype=dt) for t in zip(*data[r], strict=True)
        ]
        opt = torch.optim.AdamW(a.risk.parameters(), lr=0.018, weight_decay=0.05)
        for step in range(81):
            pred = (a.risk(x) - a.risk(y)) / 2
            losses = w @ (pred - target).square() / w.sum()
            if step in (0, 80):
                stats.append(
                    dict(
                        role=r,
                        pairs=len(x),
                        step=step,
                        **dict(zip(study.keys, losses.tolist(), strict=True)),
                    )
                )
            if step < 80:
                opt.zero_grad()
                losses.mean().backward()
                opt.step()
        a.risk.requires_grad_(False)
    sim.write(root / "distill.csv", stats)
    sim.pin(root / "teacher.json", prior.model(actors))


def policy(actor, e):
    x = np.asarray(e["x"])
    score, _ = actor.score(torch.as_tensor(x, dtype=dt))
    ids = list(range(len(x)))
    remaining = e.get("available", actor.budget)
    logp = 0.0
    seq = []
    for item in e["selected"]:
        f = ppo.rank.remaining_features(x, ids, actor.budget, remaining)
        z = score[ids] + torch.as_tensor(f, dtype=dt) @ actor.residual
        lp = z.log_softmax(0)
        seq.append(lp)
        logp = logp + lp[ids.index(item)]
        ids.remove(item)
        if remaining is not None:
            remaining -= round(np.expm1(8 * x[item, 0]))
    return logp, torch.cat(seq)


def batch(actor, events):
    logp, seq = zip(*(policy(actor, e) for e in events), strict=True)
    return torch.stack(logp), torch.cat(seq)


def divergence(ref, current, n):
    return (ref.exp() * (ref - current)).sum() / n


def update(actor, anchor, opt, events, values, beta):
    n = len(events)
    adv = torch.tensor(values, dtype=dt)
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    old = torch.tensor([e["logp"] for e in events], dtype=dt)
    with torch.no_grad():
        _, ref = batch(anchor, events)
        start = nn.utils.parameters_to_vector(actor.base.parameters()).clone()
    for i in range(5):
        lp, seq = batch(actor, events)
        if not i:
            torch.testing.assert_close(lp, old, atol=1e-8, rtol=0)
        ratio = (lp - old).exp()
        kl = divergence(ref, seq, n)
        entropy = -(seq.exp() * seq).sum() / n
        loss = (
            -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            + beta * kl
            - 0.002 * entropy
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.base.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        lp, seq = batch(actor, events)
        return {
            "events": n,
            "changes": sum(e["action"] for e in events),
            "entropy": float(-(seq.exp() * seq).sum() / n),
            "anchor_kl": float(divergence(ref, seq, n)),
            "delta": float(
                (nn.utils.parameters_to_vector(actor.base.parameters()) - start).norm()
            ),
        }


def learn():
    torch.manual_seed(28)
    base = sim.prev.start()
    anchor = {r: Actor(r, base[r]) for r in study.roles}
    distill(anchor)
    arms = {"v28": 12.0, "v28_free": 0.0}
    actors = {m: deepcopy(anchor) for m in arms}
    opts = {
        (m, r): torch.optim.Adam(a.base.parameters(), lr=0.0015)
        for m, v in actors.items()
        for r, a in v.items()
    }
    prices = {m: np.array([0.65, 0.45]) for m in arms}
    stats = []
    for step in range(4):
        a, data = sim.prev.grid(step, workers=8)
        sim.launch(
            a,
            data,
            {m: prior.model(v) for m, v in actors.items() if step or m == "v28"},
            True,
        )
        for m, beta in arms.items():
            samples = []
            penalties = []
            for row, g, b, events in sim.sim.episodes(
                a, data, m if step else "v28", True
            ):
                prior.audit_history(events)
                penalties.append(ppo.violation(row))
                if events:
                    rewards, _ = prior.old.credit(g, b, events)
                    returns = rewards[::-1].cumsum(0)[::-1]
                    for e, v in zip(events, returns, strict=True):
                        samples.append(
                            (
                                e,
                                v @ np.array([0.30, 0.30, 0.25, 0.10, 0.05])
                                - prices[m] @ penalties[-1],
                            )
                        )
            for r, actor in actors[m].items():
                ev, adv = zip(
                    *[(e, v) for e, v in samples if e["role"] == r], strict=True
                )
                info = update(actor, anchor[r], opts[m, r], ev, adv, beta)
                stats.append(
                    dict(
                        step=step,
                        method=m,
                        role=r,
                        beta=beta,
                        p99_price=prices[m][0],
                        tps_price=prices[m][1],
                        **info,
                    )
                )
                print(stats[-1], flush=True)
            prices[m] = ppo.dual_step(prices[m], penalties)
            sim.pin(root / f"{m}_{step}.json", prior.model(actors[m]))
        sim.write(root / "updates.csv", stats)
    sim.pin(root / "final.json", prior.model(actors["v28"]))


if __name__ == "__main__":
    learn()
