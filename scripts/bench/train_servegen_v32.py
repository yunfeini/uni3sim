"""Set action relative-value distillation and categorical PPO."""

import json

import numpy as np
import servegen_v32 as run
import torch
import train_servegen_v31 as prev
from torch import nn

from src.serving.schedule.policy.set_actor import features, options

root, sim, old, base = run.root, run.sim, prev.old, prev.base


def network():
    return nn.Sequential(nn.Linear(46, 16), nn.Tanh(), nn.Linear(16, 3)).double()


def inputs(e):
    r = e["role"]
    menu = options(e["x"], e["free"], r, e.get("available"))
    f = features(e["x"], menu, r, e["context"])
    return menu, torch.as_tensor(f, dtype=old.DT)


def values(net, x):
    v = net(x)
    return v - v[0]


def policy(net, e):
    menu, x = inputs(e)
    assert list(menu.values())[e["set_index"]] == e["selected"]
    v = values(net, x) @ x.new_tensor([0.35, 0.45, 0.2])
    lp = v.log_softmax(0)
    return torch.stack([lp[e["set_index"]], -(lp.exp() * lp).sum(), v[e["set_index"]]])


def export(model, w):
    actor = sim.study.teacher("AA")
    for r, net in model.items():
        actor[r]["set_actor"] = {
            **{k: v.tolist() for k, v in net.state_dict().items()},
            "context": old.context(w).tolist(),
        }
    return actor


def restore(name):
    data = json.loads((root / (name + ".json")).read_text())
    result = {}
    for r in sim.roles:
        net = network()
        net.load_state_dict(
            {k: torch.tensor(v, dtype=old.DT) for k, v in data[r].items()}
        )
        result[r] = net.eval()
    return result


def distill(model):
    samples = {r: [] for r in sim.roles}
    rows = []
    for key, p, w, a, b, u, alt in prev.paired_events(root):
        menu, x = inputs(a)
        index = list(menu).index(p["action"])
        assert menu["native"] == a["selected"] and menu[p["action"]] == b["selected"]
        for e in (a, b):
            ids = e["candidates"]
            assert [ids[i] for i in e["selected"]] == [
                i for i in e["dispatch"] if i in ids
            ]
        gain = np.array(
            [
                u["e2e_pct"] - alt["e2e_pct"],
                u["p99_pct"] - alt["p99_pct"],
                alt["out_tps_pct"] - u["out_tps_pct"],
            ]
        )
        rows.append(
            dict(probe=key, **p, mean_gain=gain[0], p99_gain=gain[1], tps_gain=gain[2])
        )
        samples[p["role"]].append((x, index, x.new_tensor(np.tanh(gain / 3))))
    sim.write(root / "branches.csv", rows)
    report = []
    for r, net in model.items():
        opt = torch.optim.Adam(net.parameters(), lr=0.018, weight_decay=0.002)
        for j in range(101):
            loss = torch.stack(
                [
                    (values(net, x)[idx] - target).square().mean()
                    for x, idx, target in samples[r]
                ]
            ).mean()
            if j == 0:
                initial = loss.item()
            if j == 100:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        report.append(
            {
                "role": r,
                "events": len(samples[r]),
                "initial": initial,
                "final": loss.item(),
            }
        )
    sim.write(root / "distill.csv", report)
    old.checkpoint(model, "bc", root)


def data_for(split):
    data = json.loads((run.prev.root / split / "inputs.json").read_text())
    sim.pin(root / split / "inputs.json", data)
    return data


def learn():
    torch.manual_seed(32)
    torch.set_num_threads(1)
    model = {r: network() for r in sim.roles}
    distill(model)
    prices = np.array([0.47, 0.28])
    history = []
    opts = {
        r: torch.optim.Adam(actor.parameters(), lr=0.003) for r, actor in model.items()
    }
    for split in ("round1", "round2"):
        data = data_for(split)
        arms = {"UB": None, "Explore": lambda w: export(model, w)}
        sim.rollout(split, arms, data=data, destination=root)
        samples = []
        costs = []
        for w, ref, cell in old.collect(split, arms, root):
            row, g, events = cell["Explore"]
            costs.append(base.prev.violation(row))
            if events:
                rewards, _ = base.old.credit(g, ref, events)
                adv = (
                    rewards[::-1].cumsum(0)[::-1] @ base.prev.old.WEIGHTS
                    - prices @ costs[-1]
                )
                samples.extend(
                    (dict(e, context=old.context(w)), v)
                    for e, v in zip(events, adv, strict=True)
                )
        for r, actor in model.items():
            events, values = zip(
                *[(e, v) for e, v in samples if e["role"] == r], strict=True
            )
            history.append(
                dict(
                    split=split,
                    role=r,
                    p99_price=prices[0],
                    tps_price=prices[1],
                    **base.prev.old.update_actor(
                        actor, opts[r], events, values, policy
                    ),
                )
            )
        prices = base.prev.dual_step(prices, costs)
        sim.write(root / "updates.csv", history)
        old.checkpoint(model, split, root)
    old.checkpoint(model, "final", root)
    bc = restore("bc")
    final = restore("final")
    anchor = old.restore("final")
    methods = {
        "UB": None,
        "V30": lambda w: old.export(anchor, w),
        "BC": lambda w: export(bc, w),
        "V32": lambda w: export(final, w),
    }
    for split in ("fresh", "validation"):
        sim.rollout(split, methods, data=data_for(split), destination=root)
        old.collect(split, methods, root)


if __name__ == "__main__":
    learn()
