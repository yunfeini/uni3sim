"""Factorial test of counterfactual training and the frozen V29 delay residual."""

import csv
import json
from copy import deepcopy

import numpy as np
import servegen_v31 as streams
import torch
import train_servegen_v28 as v28
import train_servegen_v34 as v34

sim, old = v34.sim, v34.old
root = v34.root.with_name("servegen_v35")
roles = sim.roles
windows = (1280, 1600)


def load(p):
    return json.loads(p.read_bytes())


def with_delay(actor):
    out = deepcopy(actor)
    assert "delay" not in out["prefill"]
    out["prefill"]["delay"] = old.load(29)["prefill"]["delay"]
    return out


def distill():
    assert with_delay(old.load(28)) == old.load(29)
    src = old.load(28)
    # V27 factorial contrasts, using the same targets as the original V28.
    data = v28.dataset(v28.study.teachers(), [])
    counts = {r: len(data[r]) for r in roles}
    weights = {r: sum(z[-1] for z in data[r]) for r in roles}
    # Compare the changed members of each V34 intervention, without treating
    # unchanged requests as positive or negative training examples.
    with (v34.root / "teacher.csv").open() as f:
        rows = {row["key"]: row for row in csv.DictReader(f)}
    cases = {w["name"]: w for w in streams.inputs("teacher")}
    from functools import lru_cache

    raw = lru_cache(maxsize=8)(lambda n, i: streams.raw(cases[n], i, "AA")[0])
    extra = {r: [] for r in roles}
    for key, p in load(v34.root / "probes.json").items():
        r, row = p["role"], rows[key]
        assert (
            row["role"] == r
            and row["action"] == p["action"]
            and row["name"] == p["name"]
        )
        e = raw(p["name"], p["lane"])[r + "-0"]["phase_gate"]["trajectory"][p["event"]]
        menu = v34.run.guard.menu(e, r)
        a, b = set(menu["native"]), set(menu[p["action"]])
        assert a - b and b - a
        f = sim.study.rank.features(np.asarray(e["x"]), r)
        gain = np.array(
            [float(row[k]) for k in ("mean_gain", "tail_gain", "rate_gain")]
        )
        for i in sorted(b - a):
            for j in sorted(a - b):
                extra[r].append(
                    (
                        f[i],
                        f[j],
                        np.tanh(gain / 4),
                        float(row["weight"]) / len(a - b) / len(b - a),
                    )
                )
    assert len(rows) == 672
    actors, stats = {}, []
    for r in roles:
        net = v28.Actor(r, src[r])
        net.risk.load_state_dict(
            {k: torch.tensor(v, dtype=v28.dt) for k, v in src[r]["risk"].items()}
        )
        assert net.export() == src[r]
        scale = weights[r] / sum(z[-1] for z in extra[r])
        pairs = data[r] + [(x, y, z, w * scale) for x, y, z, w in extra[r]]
        x, y, target, w = [
            torch.tensor(np.array(t), dtype=v28.dt) for t in zip(*pairs, strict=True)
        ]
        opt = torch.optim.AdamW(net.risk.parameters(), lr=0.01, weight_decay=0.05)
        for step in range(81):
            loss = ((net.risk(x) - net.risk(y)) / 2 - target).square().mean(1)
            if step in (0, 80):
                n = counts[r]
                stats.append(
                    {
                        "role": r,
                        "step": step,
                        "map_pairs": n,
                        "cf_pairs": len(extra[r]),
                        "map_loss": (loss[:n] @ w[:n] / weights[r]).item(),
                        "cf_loss": (loss[n:] @ w[n:] / weights[r]).item(),
                    }
                )
            if step < 80:
                opt.zero_grad()
                (loss @ w / w.sum()).backward()
                opt.step()
        net.risk.requires_grad_(False)
        actors[r] = net
    sim.write(root / "distill.csv", stats)
    sim.pin(root / "teacher.json", v28.prior.model(actors))
    return actors


def train():
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(35)
    torch.set_num_threads(1)
    actors = distill()
    anchor = deepcopy(actors)
    opts = {
        r: torch.optim.Adam(a.base.parameters(), lr=0.0015) for r, a in actors.items()
    }
    prices = np.array([0.65, 0.45])
    history = []
    for split in ("round1", "round2"):
        data = streams.generate(split, seed_base=3500000, destination=root)
        model = v28.prior.model(actors)
        methods = {"UB": None, "Explore": lambda w, model=model: model}
        sim.rollout(split, methods, data=data, destination=root)
        samples, costs = [], []
        for w, ref, cell in old.collect(split, methods, root):
            row, g, events = cell["Explore"]
            costs.append(v28.ppo.violation(row))
            if events:
                rewards, _ = v28.prior.old.credit(g, ref, events)
                adv = (
                    rewards[::-1].cumsum(0)[::-1]
                    @ np.array([0.30, 0.30, 0.25, 0.10, 0.05])
                    - prices @ costs[-1]
                )
                samples.extend(zip(events, adv, strict=True))
        for r in roles:
            ev, values = zip(
                *[(e, v) for e, v in samples if e["role"] == r], strict=True
            )
            info = v28.update(actors[r], anchor[r], opts[r], ev, values, 12.0)
            history.append(dict(split=split, role=r, **info))
        prices = v28.ppo.dual_step(prices, costs)
        sim.write(root / "updates.csv", history)
        sim.pin(root / (split + ".json"), v28.prior.model(actors))
    sim.pin(root / "final.json", v28.prior.model(actors))


def models():
    paper = load(root / "final.json")
    return {
        "UB": None,
        "V28": old.load(28),
        "V29": old.load(29),
        "Paper": paper,
        "Hybrid": with_delay(paper),
    }


def evaluate():
    import external_servegen_v34 as ext

    methods = {
        k: (None if obj is None else lambda w, obj=obj: obj)
        for k, obj in models().items()
    }
    for split in ("fresh", *[f"test{i}" for i in windows]):
        if split == "fresh":
            data = streams.generate(split, seed_base=3510000, destination=root)
        else:
            ext.start = int(split[4:])
            data = [dict(w, split=split) for w in ext.cases()]
            sim.pin(root / split / "inputs.json", data)
        sim.rollout(split, methods, data=data, destination=root)
        old.collect(split, methods, root)


if __name__ == "__main__":
    train()
    evaluate()
