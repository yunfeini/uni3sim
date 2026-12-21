"""Learn a downside head, hard-mask repeated deferrals and anchor PPO to the teacher."""

import json
from collections import defaultdict
from copy import deepcopy

import numpy as np
import servegen_v33 as run
import torch
import train_servegen_v32 as prev
from torch import nn

from src.serving.schedule.policy.set_actor import features

root, sim, old, base = run.root, run.sim, prev.old, prev.base
MIX = [0.35, 0.45, 0.2, -0.45]


def inputs(e):
    menu = run.menu(e, e["role"])
    x = features(e["x"], menu, e["role"], e["context"])
    return menu, torch.as_tensor(x, dtype=old.DT)


def labels():
    raw = run.prior.prev.raw
    records = []
    groups = defaultdict(list)
    origins = {w["name"]: w for w in run.prior.prev.inputs("teacher")}
    for w in json.loads((root / "teacher/inputs.json").read_text()):
        original = origins[w["origin"]]
        i, j, r = w["lane"], w["event"], w["role"]
        first = raw(original, i, "AA")[0][r + "-0"]["phase_gate"]["trajectory"]
        event = dict(first[j], context=old.context(w), role=r)
        menu, x = inputs(event)
        assert list(menu) == w["actions"]
        paths = old.read(original, "AA")[0]
        scores = {}
        digest = None
        lane = w["rows"][i :: w["q"]]
        for m in menu:
            pools, sha = raw(w, i, m, root)
            if digest is None:
                digest = sha
            assert sha == digest
            history = pools[r + "-0"]["phase_gate"]["trajectory"]
            assert first[:j] == history[:j]
            e = history[j]
            assert all(
                e.get(k) == event.get(k)
                for k in ("x", "candidates", "t", "available", "free")
            )
            assert e["selected"] == menu[m] and e["forced"] == (m != "native")
            ids = e["candidates"]
            assert [ids[l] for l in e["selected"]] == [
                rid for rid in e["dispatch"] if rid in ids
            ]
            combined = {p["request_id"]: p for p in paths}
            local = {p["request_id"]: p for p in pools["prefill-0"]["pd_paths"]}
            assert len(local) == len(lane)
            for row in lane:
                rid = row["request_id"]
                p = local[rid]
                offset = lane[0]["arrival_s"]
                assert abs(p["arrival"] + offset - row["arrival_s"]) < 1e-6
                combined[rid] = dict(
                    p,
                    arrival=row["arrival_s"],
                    finish=p["finish"] + offset,
                    y=row["output_tokens"],
                )
            scores[m] = old.score(list(combined.values()))
        for idx, m in enumerate(menu):
            if not idx:
                continue
            change = prev.prev.delta(scores[m], scores["native"])
            g = np.array(
                [-change["e2e_pct"], -change["p99_pct"], change["out_tps_pct"]]
            )
            records.append(
                {
                    "origin": w["origin"],
                    "role": r,
                    "event": j,
                    "lane": i,
                    "draw": w["draw"],
                    "action": m,
                    "mean": g[0],
                    "tail": g[1],
                    "tps": g[2],
                }
            )
            groups[w["origin"], r, m].append((x, idx, g))
    sim.write(root / "teacher.csv", records)
    samples = defaultdict(list)
    for (_, r, _), pair in groups.items():
        (x, idx, g), (y, j, h) = pair
        assert torch.equal(x, y) and idx == j
        downside = max(0, -min(g[1], h[1]) - 1, -min(g[2], h[2]) - 1)
        target = np.tanh(np.r_[(g + h) / 2, downside] / 3)
        samples[r].append((x, idx, x.new_tensor(target)))
    return samples


def network():
    return nn.Sequential(nn.Linear(46, 16), nn.Tanh(), nn.Linear(16, 4)).double()


def export(model, w):
    actor = prev.export(model, w)
    for r in sim.roles:
        actor[r].update(run.guard(r))
        actor[r]["set_actor"]["mix"] = MIX
    return actor


def restore(name, root=root):
    state = json.loads((root / (name + ".json")).read_text())
    model = {r: network() for r in sim.roles}
    for r, net in model.items():
        net.load_state_dict(
            {k: torch.as_tensor(v, dtype=old.DT) for k, v in state[r].items()}
        )
    return model


def distill(model):
    samples = labels()
    report = []
    for r, net in model.items():
        opt = torch.optim.Adam(net.parameters(), lr=0.015, weight_decay=0.003)
        for j in range(81):
            loss = torch.stack(
                [(prev.values(net, x)[i] - y).square().mean() for x, i, y in samples[r]]
            ).mean()
            if j == 0:
                initial = loss.item()
            if j == 80:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        report.append(
            {
                "role": r,
                "actions": len(samples[r]),
                "initial": initial,
                "final": loss.item(),
            }
        )
    sim.write(root / "distill.csv", report)
    old.checkpoint(model, "bc", root)


def logits(net, x):
    return (prev.values(net, x) @ x.new_tensor(MIX)).log_softmax(0)


def update(net, anchor, events, adv):
    rows = []
    for e, v in zip(events, adv, strict=True):
        menu, x = inputs(e)
        assert list(menu.values())[e["set_index"]] == e["selected"]
        assert abs(logits(net, x)[e["set_index"]].item() - e["logp"]) < 1e-8
        if len(menu) > 1:
            rows.append((x, e["set_index"], e["logp"], v, logits(anchor, x).detach()))
    assert rows
    a = torch.as_tensor([r[3] for r in rows], dtype=old.DT)
    a = (a - a.mean()) / a.std(unbiased=False).clamp_min(1e-6)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)

    def evaluate():
        lp = [logits(net, r[0]) for r in rows]
        ratio = torch.stack(
            [p[i] - o for p, (_, i, o, _, _) in zip(lp, rows, strict=True)]
        ).exp()
        kl = torch.stack(
            [(q.exp() * (q - p)).sum() for p, (*_, q) in zip(lp, rows, strict=True)]
        ).mean()
        return ratio, kl

    for _ in range(5):
        ratio, kl = evaluate()
        loss = -torch.minimum(a * ratio, a * ratio.clamp(0.85, 1.15)).mean() + 12 * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
    return {
        "events": len(events),
        "eligible": len(rows),
        "teacher_kl": evaluate()[1].item(),
    }


def learn():
    torch.manual_seed(33)
    torch.set_num_threads(1)
    model = {r: network() for r in sim.roles}
    distill(model)
    teacher = deepcopy(model)
    history = []
    prices = np.array([0.6, 0.3])
    for split in ("round1", "round2"):
        data = run.prior.prev.generate(split, seed_base=3300000, destination=root)
        arms = {"UB": None, "Explore": lambda w: export(model, w)}
        sim.rollout(split, arms, data=data, destination=root)
        samples = []
        costs = []
        for w, ref, cell in old.collect(split, arms, root):
            row, g, events = cell["Explore"]
            costs.append(base.prev.violation(row))
            if events:
                rewards, _ = base.old.credit(g, ref, events)
                tail = max(1, int(np.ceil(0.05 * len(g))))

                def risk(group, tail=tail):
                    return np.mean(sorted(p["e2e"] for p in group)[-tail:])

                cvar = max(0, 100 * (risk(g) / risk(ref) - 1))
                adv = (
                    rewards[::-1].cumsum(0)[::-1] @ base.prev.old.WEIGHTS
                    - prices @ costs[-1]
                    - 0.25 * cvar
                )
                samples.extend(
                    (dict(e, context=old.context(w)), v)
                    for e, v in zip(events, adv, strict=True)
                )
        for r, actor in model.items():
            ev, ad = zip(*[(e, v) for e, v in samples if e["role"] == r], strict=True)
            history.append(
                dict(split=split, role=r, **update(actor, teacher[r], ev, ad))
            )
        prices = base.prev.dual_step(prices, costs)
        sim.write(root / "updates.csv", history)
        old.checkpoint(model, split, root)
    old.checkpoint(model, "final", root)
    final = restore("final")
    v30 = old.restore("final")
    v32 = prev.restore("final")

    def guard(w):
        actor = prev.export(v32, w)
        actor["decode"]["protect_skipped"] = True
        return actor

    methods = {
        "UB": None,
        "V30": lambda w: old.export(v30, w),
        "Guard": guard,
        "BC": lambda w: export(teacher, w),
        "V33": lambda w: export(final, w),
    }
    for tag, seed in (("new1", 340000), ("new2", 350000)):
        folder = root / tag
        data = run.prior.prev.generate("fresh", seed_base=seed, destination=folder)
        sim.rollout("fresh", methods, data=data, destination=folder)
        old.collect("fresh", methods, folder)


if __name__ == "__main__":
    learn()
