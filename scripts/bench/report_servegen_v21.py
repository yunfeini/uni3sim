"""Audit live cross-pool inputs and measure first-veto interventions."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import train_servegen_v21 as fit

sim, table = fit.sim, fit.table
audit = table.audit


def load(split):
    root = fit.root / split
    a = argparse.Namespace(split=split, source=sim.exp.cal.ROOT, root=root)
    cases = json.loads((root / "inputs.json").read_text())
    return a, {int(k) if k.isnumeric() else k: v for k, v in cases.items()}


def check_state(paths, events, cfg):
    vetoed = False
    for e in events:
        o = e["obs"]
        snap = fit.snapshot(paths, e["t"])
        if (
            snap.keys() != o["kv"].keys()
            or any(abs(snap[k] - o["kv"][k]) > 1e-8 for k in snap)
            or o["vetoed"] != vetoed
            or e["proposed"] != fit.actor.select(o, cfg["profile"], cfg["model"])
        ):
            raise ValueError(("live state mismatch", snap, o))
        vetoed |= e["proposed"] and not e["action"]


def read(a, c, w, m):
    key = "base" if m == "UB" else m
    ds, rows, spec = sim.stream(a, c, w, m)
    (paths,), pools, sig = audit.read(
        a.root / key, ds, key, rows, spec, continuous=True
    )
    if a.split == "pressure":
        n = sim.previous.PREFIX
        groups = [[p] for p in paths[:n]] + [paths[n:]]
        if len(groups[-1]) != sim.previous.COUNT:
            raise ValueError("pressure size")
    else:
        groups = [paths[i : i + sim.N] for i in range(0, len(paths), sim.N)]
        if len(paths) != sim.N * sim.WINDOWS:
            raise ValueError("missing cohort")
    for j, g in enumerate(groups):
        if (
            min(p["arrival"] for p in g) < j * sim.PERIOD
            or max(p["finish"] for p in g) >= (j + 1) * sim.PERIOD
        ):
            raise ValueError("cross-window carryover")
    for role, p in pools.items():
        records = p["window_records"]
        if (
            p["windows_finalized"] != len(records)
            or p["window_sec"] != sim.PERIOD
            or all(r["gamma"] == 0.1 for r in records)
            or any(
                r["window"] != j or r["t"] != (j + 1) * sim.PERIOD
                for j, r in enumerate(records)
            )
        ):
            raise ValueError("gamma not updated")
        audit.check_updates(groups, role, "UB", records)
    events = defaultdict(list)
    if m != "UB":
        gate = pools["decode-0"]["phase_gate"]
        cfg = spec["phase_gate"]["decode_event"]
        table.events(gate, cfg)
        for e in gate["trajectory"]:
            events[e["window"]].append(e)
        for j, ev in events.items():
            check_state(groups[j], ev, cfg)
    return groups, events, sig


def intervention(control, live, ref, ev):
    """Check the first diverging decision. Later choices follow the live path."""
    first = next(
        (i for i, e in enumerate(ev) if e["proposed"] and not e["action"]), None
    )
    cutoff = float("inf") if first is None else ev[first]["t"]
    table.paired(control, live, cutoff)
    end = None if first is None else first + 1
    for a, b in zip(ref[:end], ev[:end], strict=True):
        if any(
            a[k] != b[k]
            for k in (
                "window",
                "completed",
                "candidates",
                "t",
                "pair",
                "obs",
                "proposed",
            )
        ):
            raise ValueError("prefix mismatch")
    if first is None:
        return None
    e = ev[first]
    if not ref[first]["action"] or not e["obs"]["kv"]["pending"]:
        raise ValueError("invalid veto")
    return dict(
        **e["obs"]["kv"],
        changed=sum(
            abs(p["finish"] - q["finish"]) > 1e-8
            for p, q in zip(control, live, strict=True)
        ),
        swaps=sum(x["action"] for x in ev),
        reference=sum(x["action"] for x in ref),
        **table.difference(audit.score([live]), audit.score([control])),
    )


def bounds(bank, ids):
    """Per-load hindsight envelopes. Use the same five alternatives across splits."""
    menu = sim.MENU
    paths = [[bank[m][0][j] for m in menu] for j in ids]
    base = audit.score([g[0] for g in paths])
    requests = [p for g in paths for p in g[0]]
    scale = mean(p["x"] + p["y"] for p in requests) / 250
    plans = np.array(list(itertools.product(range(len(menu)), repeat=len(ids))))
    latency = []
    busy = []
    for groups, idx in zip(paths, plans.T, strict=True):
        latency.append(np.array([[p["e2e"] for p in g] for g in groups])[idx])
        busy.append(
            np.array(
                [
                    max(p["finish"] for p in g) - min(p["arrival"] for p in g)
                    for g in groups
                ]
            )[idx]
        )
    y = np.hstack(latency)
    tail = np.percentile(y, 99, axis=1)
    tps = sum(p["y"] for p in requests) / np.sum(busy, axis=0)
    gains = (
        -(3 * y.mean(axis=1) + 0.5 * tail) / scale + 0.5 * tps / 1000 - base["reward"]
    )
    valid = (tail <= 1.01 * base["p99"]) & (tps >= 0.99 * base["out_tps"])
    for name, mask in (("fixed", (plans == plans[:, :1]).all(axis=1)), ("bound", True)):
        best = np.argmax(np.where(mask & valid, gains, -np.inf))
        plan = plans[best]
        result = audit.score([groups[i] for groups, i in zip(paths, plan, strict=True)])
        effect = table.difference(result, base)
        if not effect["safe"] or abs(effect["gain"] - gains[best]) > 1e-10:
            raise ValueError("bad oracle scoring")
        yield dict(
            method=name, choice=" ".join(menu[i] for i in plan), **result, **effect
        )


def client(a, c, w, methods):
    bank = {}
    cells = []
    veto = []
    levels = (
        {c: [sim.previous.PREFIX]}
        if a.split == "pressure"
        else {
            level: [j for j, v in enumerate(w["levels"]) if v == level]
            for level in sim.SCALES
        }
    )
    for m in methods:
        groups, events, sig = bank[m] = read(a, c, w, m)
        if sig != bank["UB"][2]:
            raise ValueError("input drift")
        for j, g in enumerate(groups):
            ev = events[j]
            t = next((e["t"] for e in ev if e["action"]), float("inf"))
            table.paired(bank["UB"][0][j], g, t)
            if m in ("veto", "cap", "clear"):
                ctl, ref, _ = bank["renew"]
                effect = intervention(ctl[j], g, ref[j], ev)
                if effect and m == "veto":
                    veto.append(
                        dict(
                            client=w["client"],
                            level=c if a.split == "pressure" else w["levels"][j],
                            window=j,
                            **effect,
                        )
                    )
        for level, ids in levels.items():
            base = audit.score([bank["UB"][0][j] for j in ids])
            score = audit.score([groups[j] for j in ids])
            ev = [e for j in ids for e in events[j]]
            if a.split == "pressure" and m in ("UB", "renew"):
                with (sim.previous.ROOT / "renew.csv").open() as f:
                    row = next(
                        r
                        for r in csv.DictReader(f)
                        if r["level"] == level and r["method"] == m
                    )
                if any(abs(score[k] - float(row[k])) > 1e-8 for k in score):
                    raise ValueError("V20 control drift")
            cells.append(
                dict(
                    client=w["client"],
                    level=level,
                    method=m,
                    events=len(ev),
                    pending=sum(e["obs"]["kv"]["pending"] > 0 for e in ev),
                    denied=sum(e["proposed"] and not e["action"] for e in ev),
                    swaps=sum(e["action"] for e in ev),
                    **score,
                    **table.difference(score, base),
                )
            )
    ceiling = [
        dict(client=w["client"], level=level, **row)
        for level, ids in levels.items()
        for row in bounds(bank, ids)
    ]
    return cells, veto, ceiling


def report(split):
    a, cases = load(split)
    cells, veto, ceiling = [], [], []
    methods = sim.MENU if split == "teacher" else (*sim.MENU, "actor")
    for c, w in cases.items():
        cs, vs, bs = client(a, c, w, methods)
        cells.extend(cs)
        veto.extend(vs)
        ceiling.extend(bs)
        print(split, c, len(vs), "interventions", flush=True)
    sim.exp.cal.write(a.root / "cells.csv", cells)
    sim.exp.cal.write(a.root / "bounds.csv", ceiling)
    if veto:
        sim.exp.cal.write(a.root / "veto.csv", veto)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=(*sim.CLIENTS, "pressure"), required=True)
    report(p.parse_args().split)
