"""Probe a deferred prompt on sampled V28 training trajectories only."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import servegen_v28 as prev

from src.serving.schedule.policy import neural_rank as rank

sim = prev.prev
root = prev.root.with_name("servegen_v29")


def load(path):
    return json.loads(path.read_text())


def select(events):
    options = []
    for j, e in enumerate(events):
        for i, x in enumerate(e["x"]):
            if i not in e["selected"]:
                options.append((x[0] + 0.4 * x[3] + 0.25 * np.log1p(x[27]), j, i))
    result = {}
    for _, j, i in sorted(options, reverse=True):
        result.setdefault(j, i)
        if len(result) == 2:
            break
    return result


def probe(step):
    a, data = sim.prev.grid(step, 4)
    data = {c: data[c] for c in (53, 129)}
    src = load(a.root / "v28/actor.json")
    groups = list(sim.sim.episodes(a, data, "v28", True))
    meta = {}
    jobs = []
    for row, g, b, ev in groups:
        if row["window"] != 2:
            continue
        c = row["client"]
        events = [e for e in ev if e["role"] == "prefill"]
        for j, i in select(events).items():
            name = f"front29_{c}_{j}"
            m = deepcopy(src)
            m["prefill"].update(control_window=2, control_ordinal=j, probe_front=i)
            sim.pin(a.root / name / "actor.json", m)
            jobs.append((c, dict(data[c], explore=True), name))
            meta[name] = (c, i, row, g, b, ev, ev.index(events[j]))
    sim.sim.old.launch(a, jobs, sim.sim.stream, min_updates=2)
    rows = []
    for name, (c, i, row, g, b, ev, idx) in meta.items():
        trials = list(sim.sim.episodes(a, {c: data[c]}, name, True))
        for alt in trials[:2]:
            base = next(
                t
                for t in groups
                if t[0]["client"] == c and t[0]["window"] == alt[0]["window"]
            )
            if alt[1:] != base[1:]:
                raise ValueError("early divergence")
        other, paths, ref, branch = trials[-1]
        if (
            ref != b
            or [k for k, e in enumerate(branch) if e["forced"]] != [idx]
            or ev[:idx] != branch[:idx]
        ):
            raise ValueError("probe timing")
        e, t = ev[idx], branch[idx]
        if any(
            e[k] != t[k]
            for k in ("x", "kv", "candidates", "available", "free", "t", "role")
        ) or t["selected"] != rank.promote(
            e["x"], e["selected"], i, e["available"], e["free"]
        ):
            raise ValueError("probe state")
        rid = e["candidates"][i]
        old, new = [
            next(p for p in cohort if p["request_id"] == rid) for cohort in (g, paths)
        ]
        effect = {
            k: 1000 * (old[k] - new[k]) for k in ("e2e", "p_wait", "kv_wait", "d_wait")
        }
        rows.append(
            {
                "step": step,
                "client": c,
                "event": idx,
                "index": i,
                "prompt": old["x"],
                "skips": e["x"][i][-1],
                "gain": (prev.gain(other) - prev.gain(row)).tolist(),
                "effect": effect,
                "x": e["x"],
                "selected": e["selected"],
                "trial": t["selected"],
            }
        )
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        rows = [r for group in pool.map(probe, range(4)) for r in group]
    sim.pin(root / "probes.json", rows)
    print(len(rows))
