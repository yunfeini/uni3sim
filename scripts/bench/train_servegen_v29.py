"""Learn an event-level residual from paired ServeGen interventions, then PPO."""

from copy import deepcopy

import numpy as np
import servegen_v29 as study
import torch
import train_servegen_v28 as old
from torch import nn

from src.serving.schedule.policy import context_rank as cr

root = study.root
sim = study.sim
dt = old.dt


class Actor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.budget = model["budget"]
        self.residual = torch.tensor(model["residual"], dtype=dt)
        self.base = nn.Sequential(
            nn.Linear(12, 12), nn.Tanh(), nn.Linear(12, 1, bias=False), nn.Tanh()
        ).to(dt)
        nn.init.zeros_(self.base[2].weight)

    def score(self, x):
        a = x.detach().numpy()
        scores, value = cr.risk_scores(a, self.model)
        delta = self.base(torch.from_numpy(cr.delay_features(a))).flatten()
        return torch.from_numpy(scores) + delta, x.new_tensor(value)

    def export(self):
        return dict(
            self.model, delay={k: v.tolist() for k, v in self.base.state_dict().items()}
        )


def fit(actor, probes):
    x, y = [], []
    for row in probes:
        f = cr.delay_features(np.asarray(row["x"]))
        x.append([f[row["index"]], f[row["selected"][-1]]])
        mean, p99, tps = row["gain"]
        y.append(np.tanh((0.25 * mean + 0.5 * p99 + 0.25 * tps) / 4))
    x = torch.tensor(np.asarray(x), dtype=dt)
    y = torch.tensor(np.asarray(y), dtype=dt)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.018, weight_decay=0.04)

    def measure():
        score = actor.base(x).squeeze(-1)
        pred = (score[:, 0] - score[:, 1]) / 2
        return (pred - y).square().mean() + 0.04 * score.square().mean()

    initial = measure().item()
    for _ in range(50):
        opt.zero_grad()
        loss = measure()
        loss.backward()
        opt.step()
    return {"initial": initial, "final": measure().item(), "samples": len(x)}


def wait_tail(paths, events):
    # Integrate time spent waiting at P, at handoff and before D dispatch.
    times = np.array([e["t"] for e in events[1:]] + [np.inf])[:, None]
    delays = np.zeros((len(times), len(paths)))
    for j, p in enumerate(paths):
        for start, duration in (
            (p["arrival"], p["p_wait"]),
            (p["p_end"], p["kv_wait"]),
            (p["handoff"] + p["link_wait"] + p["transfer"], p["d_wait"]),
        ):
            delays[:, j] += np.clip(times[:, 0] - start, 0, duration)
    k = int(np.ceil(0.1 * len(paths)))
    return np.sort(delays, axis=1)[:, -k:].mean(1)


def advantages(g, b, ev):
    rewards, _ = old.prior.old.credit(g, b, ev)
    base = wait_tail(b, ev)
    potential = 100 * (base - wait_tail(g, ev)) / max(0.1, base[-1])
    extra = np.diff(potential, prepend=0.0)
    return np.column_stack((rewards, extra))[::-1].cumsum(0)[::-1]


def train():
    torch.manual_seed(29)
    src = study.load(study.prev.root / "final.json")
    teacher = Actor(src["prefill"])
    probes = study.load(root / "probes.json")
    stats = fit(teacher, probes)
    sim.pin(root / "distill.json", stats)

    def export(a):
        return dict(src, prefill=a.export())

    sim.pin(root / "teacher.json", export(teacher))
    weights = {"v29": 0.24, "v29_plain": 0.0}
    actors = {m: deepcopy(teacher) for m in weights}
    opts = {m: torch.optim.Adam(a.parameters(), lr=0.012) for m, a in actors.items()}
    updates = []
    for step in (4, 5, 6):
        a, data = sim.prev.grid(step, workers=8)
        sim.launch(
            a,
            data,
            {m: export(actor) for m, actor in actors.items() if step > 4 or m == "v29"},
            True,
        )
        for m, weight in weights.items():
            local = []
            for row, g, b, ev in sim.sim.episodes(
                a, data, m if step > 4 else "v29", True
            ):
                old.prior.audit_history(ev)
                if not ev:
                    continue
                costs = old.ppo.violation(row)
                for e, v in zip(ev, advantages(g, b, ev), strict=True):
                    if e["role"] == "prefill":
                        value = (
                            v @ np.array([0.30, 0.3, 0.25, 0.10, 0.05, weight])
                            - np.array([0.65, 0.45]) @ costs
                        )
                        local.append((e, value))
            events, values = zip(*local, strict=True)
            info = old.update(actors[m], teacher, opts[m], events, values, 8.0)
            updates.append(dict(step=step, method=m, tail_weight=weight, **info))
            print(updates[-1], flush=True)
            sim.pin(root / f"{m}_{step}.json", export(actors[m]))
        sim.write(root / "updates.csv", updates)
    sim.pin(root / "final.json", export(actors["v29"]))


if __name__ == "__main__":
    train()
