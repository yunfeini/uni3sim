"""Paired PD comparison and counterfactual action audit for V23."""

import argparse
import csv
import json
from statistics import mean

import servegen_v23 as sim

from src.serving.schedule.policy import neural_rank as rank

ROOT = sim.ROOT
NAMES = ("UB", "Roll", "V22b", "bc", "scratch", "warm")
METRICS = ("e2e_ms", "p99_ms", "ttft_ms", "tpot_ms", "out_tps")
PCTS = tuple(k.removesuffix("_ms") + "_pct" for k in METRICS)


def model(path):
    return json.loads(path.read_text())


def greedy(policy, e):
    return set(rank.decision(e["x"], e["free"], {"model": policy}, None)["selected"])


def outside(e):
    """Can the old single swap heuristic even produce this set at this state?"""
    free = e["free"]
    base = set(range(free))
    selected = set(e["selected"])
    if base == selected:
        return False
    # x[1] is a monotone, unrounded transformation of predicted remaining length.
    cost = [v[1] for v in e["x"]]
    old = max(range(free), key=lambda j: (cost[j], j))
    new = min(range(free, len(cost)), key=cost.__getitem__)
    return cost[new] >= cost[old] or selected != (base - {old}) | {new}


def diagnose():
    rows = []
    for i in range(len(sim.TRAIN)):
        a, data = sim.grid(i, 1)
        for m in ("warm", "scratch"):
            folder = a.root / m
            start = model(folder / "actor.json")
            end = model(folder / "updated.json")
            target = ROOT / (
                f"round{i + 1}" if i + 1 < len(sim.TRAIN) else "validation"
            )
            if end != model(target / m / "actor.json"):
                raise ValueError("next rollout did not use updated weights")
            events = [
                e
                for c, w in data.items()
                for _, ev in sim.paired(a, c, w, m, True)
                for e in ev
            ]
            rows.append(
                {
                    "round": i + 1,
                    "method": m,
                    "events": len(events),
                    "changed": sum(e["action"] for e in events),
                    "outside": sum(outside(e) for e in events),
                    "greedy_shift": sum(
                        greedy(start, e) != greedy(end, e) for e in events
                    ),
                }
            )
    sim.exp.cal.write(ROOT / "behavior.csv", rows)
    print("on-policy behavior", rows, flush=True)


def servegen():
    a, data = sim.grid(-1, 1)
    rows = []
    bc = model(a.root / "bc" / "actor.json")
    if bc != model(ROOT / "round0" / "warm" / "actor.json"):
        raise ValueError("BC weights differ")
    for c, w in data.items():
        for m in NAMES:
            for d, ev in sim.paired(a, c, w, m):
                if not d["window"]:
                    continue
                row = {
                    "suite": "ServeGen",
                    "source": str(c),
                    "load": ("low", "high")[d["window"] - 1],
                    "method": "UniBoost" if m == "UB" else m,
                    "n": d["n"],
                    **{
                        k: 1000 * d[k[:-3]] if k.endswith("_ms") else d[k]
                        for k in METRICS
                    },
                    **{k: d[k] for k in (*PCTS, "gain", "safe", "events", "changes")},
                    "outside": None,
                    "vs_bc": None,
                }
                if m in NAMES[3:]:
                    row.update(
                        outside=sum(outside(e) for e in ev),
                        vs_bc=sum(set(e["selected"]) != greedy(bc, e) for e in ev),
                    )
                rows.append(row)
    return rows


def external():
    import tail_servegen_v23 as tail
    import workbook_servegen_v22 as prev

    rows = []
    for d in prev.external():
        if d["method"] not in ("UniBoost", "Roll", "V22b"):
            continue
        rows.append(
            {
                "suite": "External",
                "source": d["source"],
                "load": d["load"],
                "method": d["method"],
                "n": 24,
                **{k: float(d[k]) for k in (*METRICS, *PCTS, "gain")},
                "safe": str(d["safe"]) == "True",
                "events": int(d.get("events") or 0),
                "changes": int(d.get("swaps") or 0),
                "outside": None,
                "vs_bc": None,
            }
        )
    bc = model(ROOT / "validation" / "bc" / "actor.json")
    for m in NAMES[3:]:
        folder = ROOT / "validation" / m
        lock = model(folder / "external_lock.json")
        if lock != {
            "model": sim.exp.sg.sha(folder / "actor.json"),
            "profile": sim.exp.sg.sha(sim.upper.study.PRIOR),
            "prior": sim.exp.sg.sha(sim.exp.cal.ROOT / "prior.json"),
        }:
            raise ValueError("external checkpoint drift")
        with (folder / "external.csv").open() as f:
            for d in csv.DictReader(f):
                key = d["source"] + "_" + d["load"]
                raw = model(
                    folder / "external" / key / "results" / f"{key}_s1_{m}.json"
                )
                ev = sim.exp.rr.grid.policy_stats_by_pool(raw)["decode-0"][
                    "phase_gate"
                ]["trajectory"]
                if len(ev) != int(d["events"]) or any(e["window"] != 12 for e in ev):
                    raise ValueError("external window drift")
                trace = (
                    sim.prev.fit.root.parent
                    / "servegen_v16"
                    / "comparison"
                    / "warm"
                    / "traces"
                    / f"{key}.csv"
                )
                with trace.open() as source:
                    history = list(csv.DictReader(source))[:12]
                pairs = [
                    (int(p["input_tokens"]), int(p["output_tokens"]))
                    for p in history
                    if int(p["output_tokens"]) > 1
                ]
                profile = rank.strategy_map.rolling([pairs], sim.upper.shared())
                tail.check_profile(ev, profile)
                rows.append(
                    {
                        "suite": "External",
                        "source": d["source"],
                        "load": d["load"],
                        "method": m,
                        "n": int(d["n"]),
                        **{k: float(d[k]) for k in (*METRICS, *PCTS, "gain")},
                        "safe": d["safe"] == "True",
                        "events": len(ev),
                        "changes": int(d["swaps"]),
                        "outside": sum(outside(e) for e in ev),
                        "vs_bc": sum(set(e["selected"]) != greedy(bc, e) for e in ev),
                    }
                )
    return rows


def summarize(rows):
    output = []
    for suite in dict.fromkeys(r["suite"] for r in rows):
        subset = [r for r in rows if r["suite"] == suite]
        base = {
            (d["source"], d["load"]): d for d in subset if d["method"] == "UniBoost"
        }
        n = 6 if suite == "External" else 8
        if len(base) != n:
            raise ValueError("missing controls")
        for m in ("UniBoost", *NAMES[1:]):
            cells = [r for r in subset if r["method"] == m]
            if (
                len(cells) != n
                or {(d["source"], d["load"]) for d in cells} != base.keys()
            ):
                raise ValueError("incomplete grid")
            for d in cells:
                b = base[d["source"], d["load"]]
                if d["n"] != 24 or any(
                    abs(100 * (d[k] / b[k] - 1) - d[v]) > 1e-7
                    for k, v in zip(METRICS, PCTS, strict=True)
                ):
                    raise ValueError("paired metric drift")
                excess = max(0, d["p99_pct"] - 1) + max(0, -d["out_tps_pct"] - 1)
                if d["safe"] != (excess == 0):
                    raise ValueError("constraint drift")
                d["utility"] = d["gain"] - 0.02 * (excess > 0) - 0.002 * excess
            row = {
                "suite": suite,
                "method": m,
                "cells": n,
                "breaches": sum(not d["safe"] for d in cells),
                **{k: mean(d[k] for d in cells) for k in (*PCTS, "gain", "utility")},
                **{
                    k: sum(d[k] for d in cells) if cells[0][k] is not None else None
                    for k in ("events", "changes", "outside", "vs_bc")
                },
            }
            print(
                suite,
                m,
                *(
                    round(v, 6) if isinstance(v, float) else v
                    for v in list(row.values())[2:]
                ),
            )
            output.append(row)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=["training", "validation", "all"], default="all")
    a = p.parse_args()
    diagnose()
    if a.only != "training":
        cells = servegen()
        if a.only == "all":
            cells += external()
        stats = summarize(cells)
        sim.exp.cal.write(ROOT / "comparison.csv", cells)
        sim.exp.cal.write(ROOT / "summary.csv", stats)
