"""Budget-aware constrained PPO, warm-started from V24, ServeGen only."""

import numpy as np
import servegen_v25 as sim
import torch
import train_servegen_v24 as old
from torch import nn

rank = old.v23.rank
DT = old.DT


class Actor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = old.v23.reload(model)
        self.residual = nn.Parameter(torch.tensor(model["residual"], dtype=DT))
        self.budget = model.get("budget")

    def score(self,x):
        return self.base(x)

    def export(self):
        m = self.base.export()
        m["residual"] = self.residual.tolist()
        if self.budget is not None:
            m["budget"] = self.budget
        return m


def policy(actor, event):
    x = np.asarray(event["x"])
    scores, value = actor.score(torch.as_tensor(x, dtype=DT))
    ids = list(range(len(x)))
    remaining = event.get("available", actor.budget)
    logp = entropy = 0.0
    for item in event["selected"]:
        f = rank.remaining_features(x, ids, actor.budget, remaining)
        logits = scores[ids] + torch.as_tensor(f, dtype=DT) @ actor.residual
        lp = logits.log_softmax(0)
        logp = logp + lp[ids.index(item)]
        entropy = entropy - (lp.exp() * lp).sum()
        ids.remove(item)
        if remaining is not None:
            remaining -= round(np.expm1(8 * x[item, 0]))
    return torch.stack([logp, entropy, value])


def credit(g, b, events):
    # A truncated prefix only displaces requests within the executable count.
    rewards, states = old.credit(
        g, b, [dict(e, free=len(e["selected"])) for e in events]
    )
    times = np.array([e["t"] for e in events[1:]] + [np.inf])[:, None]

    def emitted(paths):
        first = times >= [p["arrival"] + p["ttft"] for p in paths]
        complete = times >= [p["finish"] for p in paths]
        return first.sum(1) + complete @ np.array([p["y"] - 1 for p in paths])

    # Credit the first token on TTFT, credit the response balance on completion.
    # Paired streams necessarily have equal output totals at drain.
    potential = 20.0 * (emitted(g) - emitted(b)) / sum(p["y"] for p in g)
    if potential[-1] != 0:
        raise ValueError("unbalanced output totals")
    rewards[:, 2] += np.diff(potential, prepend=0.0)
    return rewards, states


def violation(row):
    return np.maximum(0.0, np.array([row["p99_pct"], -row["out_tps_pct"]]) - 1.0)


def dual_step(prices, costs):
    # Allow 0.5 percentage point mean excess per objective.
    return np.clip(prices + 0.04 * (np.mean(costs, axis=0) - 0.5), 0.0, 1.5)


def learn():
    torch.manual_seed(250)
    torch.set_num_threads(1)
    model = sim.initial()
    actors = {r: Actor(model[r]) for r in sim.prev.ROLES}
    opts = {
        r: torch.optim.Adam(
            [
                {"params": actor.base.parameters(), "lr": 0.001},
                {"params": [actor.residual], "lr": 0.015},
            ]
        )
        for r, actor in actors.items()
    }
    critic = old.Critic()
    optimizer = torch.optim.Adam(critic.parameters(), lr=0.003)
    prices = np.array([0.15, 0.2])
    updates = []
    for step in range(sim.STEPS):
        a, data = sim.run(step, {"joint": model})
        rows = []
        samples = []
        traces = []
        for row, g, b, ev in sim.prev.episodes(a, data, "joint", True):
            rows.append(row)
            if not ev:
                continue
            rewards, states = credit(g, b, ev)
            np.testing.assert_allclose(
                rewards.sum(0)[:4],
                [
                    row[k + "_pct"] * (1 if k == "out_tps" else -1)
                    for k in old.HEADS[:4]
                ],
                atol=1e-8,
            )
            values = critic(torch.from_numpy(states)).detach().numpy()
            adv = old.targets(rewards, values) @ old.WEIGHTS
            # Undiscounted trajectory constraint costs for both agents.
            adv -= prices @ violation(row)
            returns = rewards[::-1].cumsum(0)[::-1]
            for i, e in enumerate(ev):
                samples.append((e, states[i], returns[i], adv[i]))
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
        sim.write(a.root / "cells.csv", rows)
        events, x, y, advantages = zip(*samples, strict=True)
        x, y = torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(y))
        for _ in range(30):
            loss = nn.functional.smooth_l1_loss(critic(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        sim.pin(
            a.root / "critic.json",
            {k: v.tolist() for k, v in critic.state_dict().items()},
        )
        next_prices = dual_step(prices, [violation(r) for r in rows])
        for role, actor in actors.items():
            idx = [i for i, e in enumerate(events) if e["role"] == role]
            stats = old.update_actor(
                actor,
                opts[role],
                [events[i] for i in idx],
                [advantages[i] for i in idx],
                policy,
            )
            model[role] = actor.export()
            updates.append(
                dict(
                    step=step,
                    role=role,
                    p99_price=prices[0],
                    tps_price=prices[1],
                    next_p99=next_prices[0],
                    next_tps=next_prices[1],
                    **stats,
                )
            )
            print(updates[-1], flush=True)
        prices = next_prices
        sim.pin(a.root / "updated.json", model)
        sim.write(sim.ROOT / "updates.csv", updates)


if __name__ == "__main__":
    learn()
