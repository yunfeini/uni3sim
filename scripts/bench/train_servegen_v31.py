"""Paired single-action preference update and two rounds of constrained PPO."""

import csv
import json
from functools import lru_cache

import numpy as np
import servegen_v31 as run
import torch

old, sim, root = run.old, run.sim, run.root
base = old.base


def delta(stats, reference):
    return {k + "_pct": 100 * (stats[k] / reference[k] - 1) for k in old.keys}


def paired_events(root):
    teacher = {w["name"]: w for w in run.inputs("teacher")}
    # Adjacent interventions share a stream and often the same lane.
    @lru_cache(maxsize=2)
    def baseline(name, arm):
        return old.read(teacher[name], arm)[0]

    @lru_cache(maxsize=1)
    def trajectory(name, lane, arm):
        return run.raw(teacher[name], lane, arm)

    for key, p in json.loads((root / "probes.json").read_text()).items():
        w = teacher[p["name"]]
        r, i, j, m = p["role"], p["lane"], p["event"], p["arm"]
        normal, sha = trajectory(p["name"], i, m)
        trial, digest = run.raw(w, i, key, root)
        assert sha == digest
        first = normal[r + "-0"]["phase_gate"]["trajectory"]
        second = trial[r + "-0"]["phase_gate"]["trajectory"]
        assert first[:j] == second[:j] and second[j]["forced"]
        assert sum(e["forced"] for e in second) == 1
        for field in ("t", "candidates", "x", "free", "available"):
            assert first[j].get(field) == second[j].get(field)
        a = dict(first[j], role=r, context=old.context(w))
        b = dict(second[j], role=r, context=old.context(w))
        paths = baseline(p["name"], m)
        ref = baseline(p["name"], "UB")
        full = {v["request_id"]: v for v in paths}
        for v in trial["prefill-0"]["pd_paths"]:
            rid = v["request_id"]
            offset = full[rid]["arrival"] - v["arrival"]
            assert abs(offset - w["rows"][i]["arrival_s"]) < 1e-6
            full[rid] = dict(
                v,
                y=full[rid]["y"],
                arrival=v["arrival"] + offset,
                finish=v["finish"] + offset,
            )
        origin = old.score(ref)
        u = delta(old.score(paths), origin)
        alt = delta(old.score(list(full.values())), origin)
        yield key, p, w, a, b, u, alt


def labels():
    with (sim.root / "teacher_cells.csv").open() as f:
        scores = {
            (r["name"], r["method"]): float(r["utility"]) for r in csv.DictReader(f)
        }
    data = []
    audit = []
    for key, p, w, a, b, u, alt in paired_events(root):
        r, m = p["role"], p["arm"]
        assert b["selected"] == base.old.reference(a) != a["selected"]
        gap = base.utility(u) - base.utility(alt)
        other = "A" + m[1] if r == "prefill" else m[0] + "A"
        whole = scores[w["name"], m] - scores[w["name"], other]
        audit.append(
            dict(
                probe=key,
                **p,
                whole=whole,
                gap=gap,
                flip=gap * whole < 0 and min(abs(gap), abs(whole)) > 1e-6,
                **{k: u[k] - alt[k] for k in u},
            )
        )
        if abs(gap) > 1e-6:
            data.append((a, b, gap))
    sim.write(root / "branches.csv", audit)
    return data


def distill(model):
    data = labels()
    log = []
    for role, actor in model.items():
        local = [(a, b, g) for a, b, g in data if a["role"] == role]
        assert local

        def margin(actor=actor, local=local):
            return torch.stack(
                [
                    (old.policy(actor, a)[0] - old.policy(actor, b)[0])
                    / max(len(a["selected"]), len(b["selected"]))
                    for a, b, _ in local
                ]
            )

        anchor = margin().detach()
        gain = torch.tensor([g for _, _, g in local], dtype=old.DT)
        w = gain.abs().clamp(max=5)
        opt = torch.optim.Adam(actor.parameters(), lr=0.006)
        for step in range(21):
            diff = margin() - anchor
            loss = (
                torch.nn.functional.softplus(-gain.sign() * diff) * w
            ).sum() / w.sum() + 0.25 * diff.square().mean()
            if not step:
                initial = loss.item()
            if step == 20:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        log.append(
            {
                "role": role,
                "events": len(local),
                "initial": initial,
                "final": loss.item(),
            }
        )
    sim.write(root / "distill.csv", log)
    old.checkpoint(model, "bc", root)


def learn():
    torch.manual_seed(31)
    torch.set_num_threads(1)
    model = old.restore("final")
    distill(model)
    prices = np.array([0.47, 0.28])
    history = []
    opts = {
        r: torch.optim.Adam(actor.parameters(), lr=0.003) for r, actor in model.items()
    }
    for split in ("round1", "round2"):
        data = run.generate(split)
        arms = {"UB": None, "Explore": lambda w: old.export(model, w)}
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
                        actor, opts[r], events, values, old.policy
                    ),
                )
            )
        prices = base.prev.dual_step(prices, costs)
        sim.write(root / "updates.csv", history)
        old.checkpoint(model, split, root)
    old.checkpoint(model, "final", root)
    frozen = {
        m: old.restore(name, path)
        for m, name, path in (
            ("V30", "final", sim.root),
            ("BC", "bc", root),
            ("V31", "final", root),
        )
    }
    methods = {
        "UB": None,
        **{m: lambda w, v=v: old.export(v, w) for m, v in frozen.items()},
    }
    for split in ("fresh", "validation"):
        data = run.generate(split) if split == "fresh" else run.inputs(split)
        sim.pin(root / split / "inputs.json", data)
        sim.rollout(split, methods, data=data, destination=root)
        old.collect(split, methods, root)


if __name__ == "__main__":
    learn()
