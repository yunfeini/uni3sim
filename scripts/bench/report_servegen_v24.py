"""Aggregate paired cell changes, event accounting and pre-update errors."""

import csv
import json
from statistics import mean

import numpy as np
import servegen_v24 as sim
import torch
from train_servegen_v24 import HEADS, Critic, credit

ROOT = sim.ROOT


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def validation_errors():
    weights = json.loads((ROOT / f"round{sim.STEPS - 1}" / "critic.json").read_text())
    model = Critic()
    model.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float64) for k, v in weights.items()}
    )
    a, data = sim.grid(-1)
    errors = []
    for row, g, b, ev in sim.episodes(a, data, "joint", False):
        if not row["window"] or not ev:
            continue
        reward, state = credit(g, b, ev)
        returns = reward[::-1].cumsum(0)[::-1]
        pred = model(torch.from_numpy(state)).detach().numpy()
        errors.append(np.stack([abs(returns - pred), abs(returns)], axis=1))
    return np.concatenate(errors).mean(0)


def report():
    updates = read(ROOT / "updates.csv")
    if [(int(r["step"]), r["role"]) for r in updates] != [
        (i, role) for i in range(sim.STEPS) for role in sim.ROLES
    ] or any(float(r["delta"]) <= 0 for r in updates):
        raise ValueError("missing actor update")
    events = [
        e
        for i in range(sim.STEPS)
        for e in json.loads((ROOT / f"round{i}" / "credit.json").read_text())
    ]
    for role in sim.ROLES:
        rows = [r for r in updates if r["role"] == role]
        count = sum(int(r["events"]) for r in rows)
        assert count == sum(e["role"] == role for e in events)
        print(role, count, sum(int(r["changes"]) for r in rows))
    nonterminal = [e for e in events if not e["terminal"]]
    print(
        "early",
        sum(max(map(abs, e["reward"])) > 1e-8 for e in nonterminal),
        len(nonterminal),
    )
    print("repeat penalties", sum(e["reward"][4] < 0 for e in events))
    targets = np.array([e["target"] for e in events])
    pred = np.array([e["prediction"] for e in events])
    held, zero = validation_errors()
    errors = [
        {
            "head": k,
            "pre_mae": float(abs(pred[:, i] - targets[:, i]).mean()),
            "zero_mae": float(abs(targets[:, i]).mean()),
            "fit_mae": np.average(
                [float(r["after_" + k]) for r in updates],
                weights=[int(r["events"]) for r in updates],
            ),
            "early_events": sum(abs(e["reward"][i]) > 1e-8 for e in nonterminal),
            "validation_mae": held[i],
            "validation_zero_mae": zero[i],
        }
        for i, k in enumerate(HEADS)
    ]
    print(errors)
    sim.old.exp.cal.write(ROOT / "critic.csv", errors)
    cells = read(ROOT / "validation/cells.csv")
    for m, folder in (
        ("V23", sim.old.ROOT / "validation/warm"),
        ("V24", ROOT / "validation/joint"),
    ):
        external = read(folder / "external.csv")
        if len(external) != 6:
            raise ValueError("missing external cell")
        cells.extend(dict(r, method=m) for r in external)
    summary = []
    for m in dict.fromkeys(r["method"] for r in cells):
        rows = [r for r in cells if r["method"] == m]
        summary.append(
            dict(
                method=m,
                cells=len(rows),
                unsafe=sum(r["safe"] != "True" for r in rows),
                **{
                    k: mean(float(r[k + "_pct"]) for r in rows)
                    for k in sim.old.audit.METRICS
                },
            )
        )
    sim.old.exp.cal.write(ROOT / "summary.csv", summary)
    for r in summary:
        print(r)


if __name__ == "__main__":
    report()
