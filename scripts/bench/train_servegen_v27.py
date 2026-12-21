"""Factorial teacher preferences, followed by matched on-policy PPO."""

import numpy as np
import servegen_v27 as study
import torch
import train_servegen_v26 as old
from torch import nn
from validate_servegen_v26 import audit_history

prev = old.prev
root = study.ROOT


class Actor(nn.Module):
    def __init__(self, role):
        super().__init__()
        self.role = role
        self.budget = 8192 if role == "prefill" else None
        self.residual = torch.zeros(3, dtype=prev.DT)
        init = torch.zeros(48, dtype=prev.DT)
        init[::8] = torch.tensor(
            [1.5, 0, 0.3, 0, 0.2, 0] if self.budget else [0.3, 0, 1.5, 0, 0.2, 0],
            dtype=prev.DT,
        )
        self.weights = nn.Parameter(init)

    def score(self, x):
        f = study.rank.features(x.detach().numpy(), self.role)
        return torch.from_numpy(f) @ self.weights, x.new_zeros(())

    def export(self):
        return dict(study.head(self.role, False), context_rank=self.weights.tolist())


def model(actors):
    return dict(kind="dual_rank", **{r: a.export() for r, a in actors.items()})


def utility(row):
    e, p, t, f, d = [row[k + "_pct"] for k in ("e2e", "p99", "out_tps", "ttft", "tpot")]
    return (
        -0.35 * e
        - 0.25 * p
        + 0.2 * t
        - 0.15 * f
        - 0.05 * d
        - 0.5 * max(p - 1, 0)
        - 0.3 * max(-1 - t, 0)
    )


def contrasts(u):
    pa = u["SA"] - u["AA"]
    ps = u["SS"] - u["AS"]
    da = u["AS"] - u["AA"]
    ds = u["SS"] - u["SA"]
    return {
        "best": max(u, key=u.get),
        "p_a": pa,
        "p_s": ps,
        "d_a": da,
        "d_s": ds,
        "interaction": ps - pa,
        "p_flip": pa * ps < 0 and min(abs(pa), abs(ps)) > 1e-6,
        "d_flip": da * ds < 0 and min(abs(da), abs(ds)) > 1e-6,
    }


def pairs(event, short):
    role = event["role"]
    x = np.asarray(event["x"])
    f = study.rank.features(x, role)
    other = np.argsort(
        -study.rank.scores(x, study.head(role, not short)), kind="stable"
    ).tolist()
    for i in event["selected"]:
        for j in other[: other.index(i)]:
            yield f[i] - f[j]
        other.remove(i)


def distill(actors):
    a, data = study.grid()
    rows = []
    cells = {}
    for m in ("UB", *study.MENU):
        for row, _, _, ev in study.sim.episodes(a, data, m, False):
            if m != "UB":
                audit_history(ev)
                cells.setdefault((row["client"], row["window"]), {})[m] = (
                    utility(row),
                    ev,
                )
            rows.append(dict(row, utility=utility(row)))
    study.write(root / "teacher_cells.csv", rows)
    table = []
    dataset = {r: [] for r in actors}
    for (c, w), cell in cells.items():
        u = {m: v for m, (v, _) in cell.items()}
        table.append(dict(client=c, window=w, **u, **contrasts(u)))
        for idx, r in enumerate(actors):
            for peer in "AS":
                names = [m for m in study.MENU if m[1 - idx] == peer]
                win, lose = sorted(names, key=u.get, reverse=True)
                gap = u[win] - u[lose]
                if gap <= 1e-6:
                    continue
                diffs = [
                    d
                    for e in cell[win][1]
                    if e["role"] == r
                    for d in pairs(e, win[idx] == "S")
                ]
                dataset[r].extend((d, min(gap, 5) / len(diffs)) for d in diffs)
    study.write(root / "map.csv", table)
    report = []
    for r, actor in actors.items():
        if not dataset[r]:
            report.append({"role": r, "pairs": 0, "initial": 0.0, "final": 0.0})
            continue
        x, w = (
            torch.tensor(np.asarray(v), dtype=prev.DT)
            for v in zip(*dataset[r], strict=True)
        )
        prior = actor.weights.detach().clone()
        opt = torch.optim.Adam(actor.parameters(), lr=0.04)

        def loss(x=x, w=w, actor=actor, prior=prior):
            return (
                nn.functional.softplus(-x @ actor.weights) @ w / w.sum()
                + 0.015 * (actor.weights - prior).square().sum()
            )

        initial = loss().item()
        for _ in range(60):
            opt.zero_grad()
            loss().backward()
            opt.step()
        report.append(
            {"role": r, "pairs": len(w), "initial": initial, "final": loss().item()}
        )
    study.write(root / "distill.csv", report)
    study.pin(root / "bc.json", model(actors))


def learn():
    arms = {m: {r: Actor(r) for r in study.ROLES} for m in ("v27", "v27_plain")}
    distill(arms["v27"])
    opts = {
        (m, r): torch.optim.Adam(actor.parameters(), lr=0.016)
        for m, actors in arms.items()
        for r, actor in actors.items()
    }
    prices = {m: np.array([0.47, 0.28]) for m in arms}
    stats = []
    for step in range(study.prev.STEPS):
        a, data = study.prev.grid(step, workers=8)
        study.launch(a, data, {m: model(v) for m, v in arms.items()}, True)
        for m, actors in arms.items():
            samples = []
            violations = []
            for row, g, b, events in study.sim.episodes(a, data, m, True):
                audit_history(events)
                violations.append(prev.violation(row))
                if events:
                    rewards, _ = old.credit(g, b, events)
                    returns = rewards[::-1].cumsum(0)[::-1]
                    samples.extend(
                        (e, v @ prev.old.WEIGHTS - prices[m] @ violations[-1])
                        for e, v in zip(events, returns, strict=True)
                    )
            for r, actor in actors.items():
                ev, adv = zip(
                    *[(e, v) for e, v in samples if e["role"] == r], strict=True
                )
                info = prev.old.update_actor(actor, opts[m, r], ev, adv, prev.policy)
                stats.append(
                    dict(
                        step=step,
                        method=m,
                        role=r,
                        p99_price=prices[m][0],
                        tps_price=prices[m][1],
                        **info,
                    )
                )
                print(stats[-1], flush=True)
            prices[m] = prev.dual_step(prices[m], violations)
            study.pin(root / f"{m}_{step}.json", model(actors))
        study.write(root / "updates.csv", stats)
    for m, name in zip(arms, ("final", "plain"), strict=True):
        study.pin(root / f"{name}.json", model(arms[m]))


if __name__ == "__main__":
    learn()
