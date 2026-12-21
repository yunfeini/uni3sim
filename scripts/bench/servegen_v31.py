"""One-action counterfactuals on V30 factorial teachers."""

import json
from copy import deepcopy

import numpy as np
import servegen_v30 as sim
import train_servegen_v30 as old

root = sim.root.with_name("servegen_v31")


def inputs(split):
    return json.loads((sim.root / split / "inputs.json").read_text())


def raw(w, i, m, folder=sim.root):
    ds = w["name"] + f"_l{i}"
    path = (
        folder
        / "teacher"
        / f"k{w['k']}"
        / "pd_disagg"
        / ds
        / "results"
        / f"{ds}_s1_{m}.json"
    )
    data = json.loads(path.read_bytes())
    return sim.rr.grid.policy_stats_by_pool(data), data["arrival_process"][
        "request_stream_sha256"
    ]


def candidates():
    probes = {}
    for w in inputs("teacher"):
        for r, arms in zip(sim.roles, [("SA", "SS"), ("AS", "SS")], strict=True):
            for arm in arms:
                options = []
                for i in range(w["q"]):
                    pools, _ = raw(w, i, arm)
                    trajectory = pools[r + "-0"]["phase_gate"]["trajectory"]
                    for j, e in enumerate(trajectory):
                        assert e["window"] == 0
                        if e["selected"] != old.base.old.reference(dict(e, role=r)):
                            options.append((int(e["action"]), len(e["x"]), -j, i, j))
                if options:
                    *_, lane, j = max(options)
                    key = f"cf{len(probes)}"
                    probes[key] = {
                        "name": w["name"],
                        "lane": lane,
                        "event": j,
                        "role": r,
                        "arm": arm,
                    }
    return probes


def branch(p):
    m = sim.study.teacher(p["arm"])
    m[p["role"]].update(
        control_window=0, control_ordinal=p["event"], teacher_probe=True
    )
    return m


def generate(split, *, seed_base=310000, destination=root):
    from servegen import construct

    data = []
    cases = inputs("validation" if split == "fresh" else "teacher")
    for j, source in enumerate(cases):
        if split != "fresh" and (
            source["rho"] == 0.6 or j % 3 != (1 if split == "round1" else 2)
        ):
            continue
        w = deepcopy(source)
        seed = seed_base + 1000 * ["round1", "round2", "fresh"].index(split) + j
        name = f"sg_v31_{split}_{j}"
        sim.old.exp.sg.require_training_source(name)
        src, _ = sim.old.exp.sg.window(w["model"], w["client"], w["ts"])
        rng = np.random.RandomState(seed)
        n = 24 * w["q"]
        pairs = construct._sample_data_batch(src, n, rng)
        times = np.cumsum(construct._sample_iats(src, n / src.window_size, rng))
        times -= times[0]
        times *= sum(int(r["output_tokens"]) for r in pairs) / w["target"] / times[-1]
        rows = [
            {
                "request_id": f"{name}_{i}",
                "arrival_s": round(float(t), 6),
                "input_tokens": int(p["input_tokens"]),
                "output_tokens": int(p["output_tokens"]),
            }
            for i, (p, t) in enumerate(zip(pairs, times, strict=True))
        ]
        w.update(seed=seed, rows=rows, name=name, split=split)
        data.append(w)
    sim.pin(destination / split / "inputs.json", data)
    return data


if __name__ == "__main__":
    probes = candidates()
    print("probes", len(probes), flush=True)
    sim.pin(root / "probes.json", probes)
    sim.rollout(
        "teacher",
        {m: lambda w, p=p: branch(p) for m, p in probes.items()},
        data=inputs("teacher"),
        destination=root,
        include=lambda w, i, m: (
            (w["name"], i) == (probes[m]["name"], probes[m]["lane"])
        ),
    )
