"""Set attention PPO with paired, action-conditioned residual outcomes."""

from copy import deepcopy

import numpy as np
import servegen_v26 as sim
import torch
import train_servegen_v25 as prev
from torch import nn

DT = prev.DT
rank = prev.rank
ROLES = sim.sim.ROLES


class Actor(prev.Actor):
    def __init__(self, model):
        super().__init__(model)
        self.attention = nn.ParameterDict(
            {
                name: nn.Parameter(torch.randn(8, rank.DIM + 1, dtype=DT) * 0.2)
                for name in ("q", "k", "v")
            }
        )
        self.attention["out"] = nn.Parameter(torch.zeros(17, dtype=DT))
        if "attention" in model:
            self.attention.load_state_dict(
                {k: torch.tensor(v, dtype=DT) for k, v in model["attention"].items()}
            )

    def score(self, x):
        scores, value = self.base(x[:, : rank.DIM])
        q, k, v = [(x @ self.attention[name].T).tanh() for name in ("q", "k", "v")]
        context = (q @ k.T / np.sqrt(q.shape[1])).softmax(1) @ v
        z = torch.cat((v - context, v * context, x[:, -1:]), 1)
        return scores + z @ self.attention["out"], value

    def export(self):
        return dict(
            super().export(),
            attention={k: v.tolist() for k, v in self.attention.items()},
        )


def initialize():
    torch.manual_seed(260)
    torch.set_num_threads(1)
    start = sim.start()
    return {r: Actor(start[r]) for r in ROLES}


def rollout(step, actors):
    model = {"kind": "dual_rank", **{r: a.export() for r, a in actors.items()}}
    variants = {"live": model}
    for m, r in zip(("pairP", "pairD"), ROLES, strict=True):
        variants[m] = deepcopy(model)
        variants[m][r]["control_window"] = 2
    return sim.run(step, variants, 9)


def credit(g, b, events):
    # Preserve V25's joint state dimensions. Per-request history also enters
    # the action contrast directly, including on the very first admission.
    stripped = [dict(e, x=np.asarray(e["x"])[:, : rank.DIM]) for e in events]
    return prev.credit(g, b, stripped)


def reference(e):
    return rank.native_prefix(
        e["x"], e["free"], e.get("available", 8192) if e["role"] == "prefill" else None
    )


def contrast(e, selected, state):
    """Compare executable prefixes, keeping order and peer pressure."""
    x = np.asarray(e["x"])

    def summary(ids):
        candidates = x[ids]
        weights = 1 / np.arange(1, len(ids) + 1)
        return np.r_[
            np.average(candidates[:, [0, 1, 3, 5, -1]], weights=weights, axis=0),
            len(ids) / 4,
            candidates[:, 0].max(),
        ]

    diff = summary(selected) - summary(reference(e))
    p = e["role"] == "prefill"
    peer = x[0, 10:13].sum()
    return np.r_[
        diff * p,
        diff * (not p),
        diff * np.tanh(peer),
        diff * np.tanh(state[54] + state[109]),
    ]


class CounterfactualCritic:
    """Regularized five-output Q(s,a)-Q(s,native) on independent paired data."""

    def __init__(self):
        self.rows = []
        self.coef = np.zeros((28, 5))

    def fit(self, examples):
        self.rows.extend(examples)
        if self.rows:
            x = np.stack([r[0] for r in self.rows])
            y = np.stack([r[1] for r in self.rows])
            self.coef = np.linalg.solve(x.T @ x + 2 * np.eye(x.shape[1]), x.T @ y)

    def centered(self, e, state, model, seed):
        # Monte Carlo COMA baseline from current policy, never the logged draw.
        if "available" in e:
            model = dict(model, budget=e["available"])
        rng = np.random.default_rng(seed)
        choices = [
            rank.decision(e["x"], e["free"], {"model": model}, rng)["selected"]
            for _ in range(12)
        ]
        expected = np.mean([contrast(e, j, state) for j in choices], axis=0)
        return (contrast(e, e["selected"], state) - expected) @ self.coef


def intervention(main, alt, role, ordinal=0):
    # Validate shared exogenous inputs, pre-action history, and single override.
    row, g, b, events = main
    other, paths, base, trial = alt
    if b != base or (row["client"], row["window"]) != (
        other["client"],
        other["window"],
    ):
        raise ValueError("mismatched control")
    hits = [i for i, e in enumerate(trial) if e["forced"]]
    indices = [i for i, e in enumerate(events) if e["role"] == role]
    if ordinal and not 0 <= ordinal < len(indices):
        raise ValueError("missing intervention ordinal")
    idx = indices[ordinal] if indices else None
    if idx is None:
        if hits or events != trial:
            raise ValueError("spurious intervention")
        return None
    if hits != [idx] or events[:idx] != trial[:idx]:
        raise ValueError("control timing mismatch")
    e, t = events[idx], trial[idx]
    if (
        e.get("available") != t.get("available")
        or any(e[k] != t[k] for k in ("candidates", "free", "x", "kv", "t", "role"))
        or reference(e) != t["selected"]
    ):
        raise ValueError("counterfactual pre-state mismatch")
    reward, state = credit(g, b, events)
    baseline, _ = credit(paths, b, trial)
    target = reward.sum(0) - baseline.sum(0)
    if e["selected"] == t["selected"]:
        np.testing.assert_allclose(target, 0.0, atol=1e-8)
    return idx, contrast(e, e["selected"], state[idx]), target


def batch(a, data, actors, critic, prices, step):
    groups = list(sim.sim.episodes(a, data, "live", True))
    if any(e["forced"] for *_, ev in groups for e in ev):
        raise ValueError("forced action on training path")
    labels = {}
    paired = []
    examples = []
    for method, role in zip(("pairP", "pairD"), ROLES, strict=True):
        subset = {
            c: w
            for c, w in data.items()
            if (method == "pairP" and c in (53, 129)) or (method == "pairD" and c != 53)
        }
        for alt in sim.sim.episodes(a, subset, method, True):
            r = alt[0]
            if r["window"] != 2:
                continue
            c = r["client"]
            main = next(
                group
                for group in groups
                if group[0]["client"] == c and group[0]["window"] == 2
            )
            item = intervention(main, alt, role)
            if item is None:
                continue
            idx, f, target = item
            prediction = f @ critic.coef
            labels[c, idx] = target
            examples.append((f, target))
            paired.append(
                {
                    "client": c,
                    "role": role,
                    "event": idx,
                    "changed": bool(np.any(f)),
                    "target": target.tolist(),
                    "prediction": prediction.tolist(),
                    "features": f.tolist(),
                }
            )
    models = {k: a.export() for k, a in actors.items()}
    samples = []
    for row, g, b, events in groups:
        if not events:
            continue
        rewards, states = credit(g, b, events)
        np.testing.assert_allclose(
            rewards.sum(0)[:4],
            [
                row[k + "_pct"] * (1 if k == "out_tps" else -1)
                for k in prev.old.HEADS[:4]
            ],
            atol=1e-8,
        )
        returns = rewards[::-1].cumsum(0)[::-1]
        for idx, e in enumerate(events):
            centered = critic.centered(
                e, states[idx], models[e["role"]], 260000 + step * 10000 + len(samples)
            )
            label = labels.get((row["client"], idx)) if row["window"] == 2 else None
            # Use empirical paired advantage at the probed event. Elsewhere
            # shrink sampled returns toward a cross-fitted action contrast.
            advantage = 0.8 * returns[idx] + 0.2 * centered if label is None else label
            scalar = advantage @ prev.old.WEIGHTS - prices @ prev.violation(row)
            samples.append((e, scalar, centered))
    critic.fit(examples)
    sim.pin(a.root / "paired.json", paired)
    sim.write(a.root / "cells.csv", [g[0] for g in groups])
    return samples, prev.dual_step(prices, [prev.violation(g[0]) for g in groups])


def plain_batch(step, actors, prices):
    # Same initial policy, RNG and samples. Subsequent policies need fresh rollouts.
    model = {"kind": "dual_rank", **{r: a.export() for r, a in actors.items()}}
    method = "plain" if step else "live"
    a, data = sim.run(step, {method: model})
    groups = list(sim.sim.episodes(a, data, method, True))
    samples = []
    for row, g, b, events in groups:
        if not events:
            continue
        rewards, _ = credit(g, b, events)
        returns = rewards[::-1].cumsum(0)[::-1]
        for e, v in zip(events, returns, strict=True):
            if e["forced"]:
                raise ValueError("unexpected control action")
            samples.append(
                (e, v @ prev.old.WEIGHTS - prices @ prev.violation(row), None)
            )
    return a, samples, prev.dual_step(prices, [prev.violation(g[0]) for g in groups])


def learn(plain=False):
    actors = initialize()
    opts = {
        r: torch.optim.Adam(
            [
                {"params": a.base.parameters(), "lr": 0.0004},
                {"params": a.attention.parameters(), "lr": 0.018},
                {"params": [a.residual], "lr": 0.004},
            ]
        )
        for r, a in actors.items()
    }
    critic = CounterfactualCritic()
    prices = np.array([0.47, 0.28])
    stats = []
    for step in range(sim.STEPS):
        if plain:
            a, samples, next_prices = plain_batch(step, actors, prices)
        else:
            a, data = rollout(step, actors)
            samples, next_prices = batch(a, data, actors, critic, prices, step)
        for role, actor in actors.items():
            local = [(e, v) for e, v, _ in samples if e["role"] == role]
            events, values = zip(*local, strict=True)
            info = prev.old.update_actor(actor, opts[role], events, values, prev.policy)
            stats.append(
                dict(
                    step=step,
                    role=role,
                    p99_price=prices[0],
                    tps_price=prices[1],
                    truncated=sum(len(e["selected"]) < e["free"] for e in events),
                    **info,
                )
            )
            print(stats[-1], flush=True)
        sim.pin(
            a.root / ("plain.json" if plain else "updated.json"),
            {**sim.start(), **{r: a.export() for r, a in actors.items()}},
        )
        if not plain:
            sim.pin(a.root / "critic.json", critic.coef.tolist())
        sim.write(sim.ROOT / ("plain.csv" if plain else "updates.csv"), stats)
        prices = next_prices


if __name__ == "__main__":
    import sys

    plain = "--plain" in sys.argv
    learn(plain)
    if plain:
        import json

        from validate_servegen_v26 import measure

        final = json.loads(
            (sim.ROOT / f"round{sim.STEPS - 1}" / "plain.json").read_text()
        )
        a, data = sim.run(-1, {"v26_plain": final})
        measure(a, data, ["v26_plain"], "plain_validation.csv")
