"""Audit frozen ablations, on-policy credit and external trace matching."""

import csv
import json
from statistics import mean

import defer_servegen_v25 as defer
import numpy as np
import servegen_v25 as sim
import torch
import train_servegen_v25 as train

root = sim.ROOT
metrics = sim.prev.old.audit.METRICS


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def summarize(rows, method, split):
    return dict(
        split=split,
        method=method,
        cells=len(rows),
        unsafe=sum(r["safe"] != "True" for r in rows),
        **{k: mean(float(r[k + "_pct"]) for r in rows) for k in metrics},
    )


def audit():
    updates = read(root / "updates.csv")
    if [(int(r["step"]), r["role"]) for r in updates] != [
        (i, k) for i in range(sim.STEPS) for k in sim.prev.ROLES
    ]:
        raise ValueError("missing PPO update")
    for role in sim.prev.ROLES:
        rows = [r for r in updates if r["role"] == role]
        if any(float(r["delta"]) <= 0 for r in rows):
            raise ValueError("unchanged actor")
        print(
            role,
            sum(int(r["events"]) for r in rows),
            sum(int(r["changes"]) for r in rows),
        )
    events = [
        e
        for i in range(sim.STEPS)
        for e in json.loads((root / f"round{i}" / "credit.json").read_text())
    ]
    if len(events) != sum(int(r["events"]) for r in updates):
        raise ValueError("unmatched reward records")
    early = [e for e in events if not e["terminal"]]
    print(
        "nonterminal",
        len(early),
        "dense_tps",
        sum(abs(e["reward"][2]) > 1e-9 for e in early),
    )
    weights = json.loads((root / f"round{sim.STEPS - 1}" / "critic.json").read_text())
    model = train.old.Critic()
    model.load_state_dict(
        {k: torch.tensor(v, dtype=train.DT) for k, v in weights.items()}
    )
    a, data = sim.grid(-1)
    errors = []
    init = sim.initial()
    decisions = []
    for row, g, b, ev in sim.prev.episodes(a, data, "v25", False):
        if not ev or not row["window"]:
            continue
        for e in ev:
            pre = train.rank.decision(
                e["x"], e["free"], {"model": init[e["role"]]}, None
            )
            decisions.append(
                {
                    "client": row["client"],
                    "window": row["window"],
                    "role": e["role"],
                    "time": e["t"],
                    "truncated": len(e["selected"]) < e["free"],
                    "changed_order": e["selected"] != pre["selected"],
                    "changed_set": set(e["selected"]) != set(pre["selected"]),
                }
            )
        rewards, x = train.credit(g, b, ev)
        target = rewards[::-1].cumsum(0)[::-1]
        pred = model(torch.from_numpy(x)).detach().numpy()
        errors.append(np.stack([abs(pred - target), abs(target)], axis=1))
    sim.write(root / "decisions.csv", decisions)
    mae, zero = np.concatenate(errors).mean(0)
    sim.write(
        root / "critic.csv",
        [
            {
                "head": k,
                "early": sum(abs(e["reward"][i]) > 1e-9 for e in early),
                "mae": mae[i],
                "zero": zero[i],
            }
            for i, k in enumerate(train.old.HEADS)
        ],
    )


def report():
    audit()
    cells = read(root / "validation.csv") + read(root / "defer.csv")
    summary = []
    for name in dict.fromkeys(r["method"] for r in cells):
        rows = [r for r in cells if r["method"] == name]
        if {(int(r["client"]), int(r["window"])) for r in rows} != {
            (c, w) for c in sim.prev.old.VALID for w in (1, 2)
        } or len(rows) != 8:
            raise ValueError("missing validation cells")
        summary.append(summarize(rows, name, "ServeGen"))
    files = list((root / "external_defer" / "external").glob("**/results/*_V25b.json"))
    if len(files) != 6:
        raise ValueError("incomplete external replay")
    for file in files:
        pools = sim.prev.old.audit.rr.grid.policy_stats_by_pool(
            json.loads(file.read_text())
        )
        defer.check(pools["prefill-0"]["phase_gate"]["trajectory"], {})
    paired = {}
    compared = set()
    for name, folder in [
        ("V24", sim.prev.ROOT / "validation/joint"),
        ("V25", root / "external_test"),
        ("V25b", root / "external_defer"),
    ]:
        rows = read(folder / "external.csv")
        if len(rows) != 6:
            raise ValueError("missing test cells")
        summary.append(summarize(rows, name, "external"))
        compared.clear()
        for r in rows:
            key = tuple(
                r[k] for k in ("source", "load", "slice", "queues", "scale", "n")
            )
            base = [
                float(r[k if k == "out_tps" else k + "_ms"])
                / (1 + float(r[k + "_pct"]) / 100)
                for k in metrics
            ]
            if name == "V24":
                paired[key] = base
            else:
                np.testing.assert_allclose(paired[key], base, atol=1e-8, rtol=1e-9)
                compared.add(key)
        if name != "V24" and len(compared) != 6:
            raise ValueError("duplicate test cell")
    if set(paired) != compared:
        raise ValueError("test panel mismatch")
    sim.write(root / "summary.csv", summary)


if __name__ == "__main__":
    report()
