"""Full one-step frontier, gain-weighted distillation and adaptive KL."""

import csv
from copy import deepcopy

import numpy as np
import servegen_v34 as run
import torch
import train_servegen_v33 as t

root, sim, old, base = run.root, run.sim, t.old, t.base


def frontier():
    samples = {r: [] for r in sim.roles}
    records = []
    by_stream = {w["name"]: [] for w in run.prior.prev.inputs("teacher")}
    with (sim.root / "teacher_cells.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] == "AA":
                by_stream[r["name"]].append(
                    ("AA", {k + "_pct": float(r[k + "_pct"]) for k in old.keys})
                )
    for key, p, w, a, b, u, alt in t.prev.prev.paired_events(root):
        menu, x = t.inputs(a)
        idx = list(menu).index(p["action"])
        assert a["selected"] == menu["native"] and b["selected"] == menu[p["action"]]
        for e in (a, b):
            ids = e["candidates"]
            assert [ids[i] for i in e["selected"]] == [
                rid for rid in e["dispatch"] if rid in ids
            ]
        by_stream[w["name"]].append((key, alt))
        gain = np.array(
            [
                u["e2e_pct"] - alt["e2e_pct"],
                u["p99_pct"] - alt["p99_pct"],
                alt["out_tps_pct"] - u["out_tps_pct"],
            ]
        )
        risk = max(0, -gain[1] - 1, -gain[2] - 1)
        weight = 0.1 + min(4.0, abs(base.utility(alt) - base.utility(u)))
        target = x.new_tensor(np.tanh(np.r_[gain, risk] / 3))
        samples[p["role"]].append((x, idx, target, weight))
        records.append(
            dict(
                key=key,
                **p,
                weight=weight,
                mean_gain=gain[0],
                tail_gain=gain[1],
                rate_gain=gain[2],
                **alt,
            )
        )
    sim.write(root / "teacher.csv", records)
    outcomes = []
    for name, arms in by_stream.items():
        ub = {k + "_pct": 0.0 for k in old.keys}
        safe = [("UB", ub)] + [
            (k, r) for k, r in arms if r["p99_pct"] <= 1 and r["out_tps_pct"] >= -1
        ]
        for metric, (arm, row) in {
            "native": arms[0],
            "best_mean": min(arms, key=lambda a: a[1]["e2e_pct"]),
            "best_utility": max(arms, key=lambda a: base.utility(a[1])),
            "safe_mean_with_UB": min(safe, key=lambda a: a[1]["e2e_pct"]),
            "safe_utility_with_UB": max(safe, key=lambda a: base.utility(a[1])),
        }.items():
            outcomes.append(
                dict(
                    name=name,
                    metric=metric,
                    arm=arm,
                    alternatives=len(arms) - 1,
                    utility=base.utility(row),
                    **row,
                )
            )
    sim.write(root / "frontier.csv", outcomes)
    return samples


def distill(model):
    data = frontier()
    log = []
    for r, net in model.items():
        examples = data[r]
        opt = torch.optim.Adam(net.parameters(), lr=0.008, weight_decay=0.002)
        x = torch.cat([torch.stack([f[0], f[i]]) for f, i, _, _ in examples])
        y = torch.stack([y for _, _, y, _ in examples])
        weights = x.new_tensor([w for *_, w in examples])
        draws = torch.zeros(len(examples), dtype=torch.long)
        for j in range(101):
            pred = net(x)
            error = (pred[1::2] - pred[::2] - y).square().mean(1)
            loss = (error @ weights) / weights.sum()
            if j == 0:
                initial = loss.item()
            if j == 100:
                break
            opt.zero_grad()
            # Sample by utility impact once, without weighting the gradient again.
            batch = torch.multinomial(weights, min(128, len(examples)), replacement=True)
            draws += torch.bincount(batch, minlength=len(examples))
            error[batch].mean().backward()
            opt.step()
        log.append(
            {
                "role": r, "n": len(examples), "initial": initial, "final": loss.item(),
                "unique": int((draws > 0).sum()),
                "population_weight": weights.mean().item(),
                "sampled_weight": ((weights @ draws.double()) / draws.sum()).item(),
            }
        )
    sim.write(root / "distill.csv", log)
    old.checkpoint(model, "bc", root)


def adapt(beta, kl, target=0.001):
    if kl > target * 1.5:
        return min(beta * 2, 64.0)
    if kl < target / 1.5:
        return max(beta / 2, 0.25)
    return beta


def update(net, anchor, events, adv, beta):
    start = beta
    rows = []
    for e, v in zip(events, adv, strict=True):
        menu, x = t.inputs(e)
        assert list(menu.values())[e["set_index"]] == e["selected"]
        assert abs(t.logits(net, x)[e["set_index"]].item() - e["logp"]) < 1e-8
        if len(menu) > 1:
            rows.append((x, e["set_index"], e["logp"], v, t.logits(anchor, x).detach()))
    assert rows
    a = torch.as_tensor([r[3] for r in rows], dtype=old.DT)
    a = (a - a.mean()) / a.std(unbiased=False).clamp_min(1e-6)
    opt = torch.optim.Adam(net.parameters(), lr=0.004)

    def evaluate():
        lp = [t.logits(net, r[0]) for r in rows]
        ratio = torch.stack(
            [p[i] - o for p, (_, i, o, _, _) in zip(lp, rows, strict=True)]
        ).exp()
        kl = torch.stack(
            [(q.exp() * (q - p)).sum() for p, (*_, q) in zip(lp, rows, strict=True)]
        ).mean()
        return ratio, kl

    for _ in range(5):
        ratio, kl = evaluate()
        loss = -torch.minimum(a * ratio, a * ratio.clamp(0.85, 1.15)).mean() + beta * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        beta = adapt(beta, evaluate()[1].item())
    return {
        "events": len(events),
        "eligible": len(rows),
        "beta_start": start,
        "beta_end": beta,
        "teacher_kl": evaluate()[1].item(),
    }


def learn():
    torch.manual_seed(34)
    torch.set_num_threads(1)
    model = t.restore("final")
    beta = {r: 4.0 for r in sim.roles}
    distill(model)
    teacher = deepcopy(model)
    history = []
    prices = np.array([0.6, 0.3])
    for split in ("round1", "round2"):
        data = run.prior.prev.generate(split, seed_base=3400000, destination=root)
        arms = {"UB": None, "Explore": lambda w: t.export(model, w)}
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
                dict(split=split, role=r, **update(actor, teacher[r], ev, ad, beta[r]))
            )
            beta[r] = history[-1]["beta_end"]
        prices = base.prev.dual_step(prices, costs)
        sim.write(root / "updates.csv", history)
        old.checkpoint(model, split, root)
    old.checkpoint(model, "final", root)
    validate()


def validate():
    teacher = t.restore("bc", root)
    final = t.restore("final", root)
    anchor = old.restore("final")
    parent = t.restore("final")

    def admission(w):
        m = t.export(final, w)
        m["prefill"]["admission34"] = True
        return m

    methods = {
        "UB": None,
        "V30": lambda w: old.export(anchor, w),
        "V33": lambda w: t.export(parent, w),
        "BC": lambda w: t.export(teacher, w),
        "V34": lambda w: t.export(final, w),
        "Gate": admission,
    }
    for tag, seed in (("new1", 360000), ("new2", 370000)):
        folder = root / tag
        data = run.prior.prev.generate("fresh", seed_base=seed, destination=folder)
        sim.rollout("fresh", methods, data=data, destination=folder)
        old.collect("fresh", methods, folder)


if __name__ == "__main__":
    learn()
