"""ServeGen-only resource-conditioned paired PD teachers."""

import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import numpy as np
import servegen_v23 as old
import servegen_v27 as study
import sweep_pd_queues as grid

from src.serving.schedule.policy.strategy_map import rolling

rr = grid.rr
root = study.ROOT.with_name("servegen_v30")
pin, write = study.pin, study.write
roles = study.ROLES
menu = study.MENU
ref = 750
sys.path.insert(0, str(old.exp.sg.SERVEGEN))


def cases(split):
    from servegen import construct

    entries = old.exp.entries()
    train = entries["teacher"]
    valid = entries["validation"]
    assert not {c for _, c, _ in train} & {c for _, c, _ in valid}
    jobs = []
    for j, (q, k, load) in enumerate(
        itertools.product(grid.QUEUES, grid.LIMITS, grid.LOADS)
    ):
        a, b, c = j // 9, j // 3 % 3, j % 3
        if split != "teacher" and c != (a + b + {"ppo": 2, "validation": 1}[split]) % 3:
            continue
        index = len(jobs)
        group = valid if split == "validation" else train
        model, client, ts = group[
            (
                [
                    0,
                    4,
                    8,
                    1,
                    5,
                    9,
                    2,
                    6,
                    10,
                    3,
                    7,
                    11,
                    5,
                    8,
                    1,
                    9,
                    2,
                    6,
                    10,
                    3,
                    7,
                    11,
                    0,
                    4,
                    6,
                    9,
                    2,
                ][j]
                if split == "teacher"
                else index % len(group)
            )
        ]
        src, _meta = old.exp.sg.window(model, client, ts)
        seed = 300000 + 1000 * ["teacher", "ppo", "validation"].index(split) + j
        rng = np.random.RandomState(seed)
        history = construct._sample_data_batch(
            src, 96, np.random.RandomState(seed + 500)
        )
        profile = rolling(
            [[(int(r["input_tokens"]), int(r["output_tokens"])) for r in history]], None
        )
        count = 24 * q
        pairs = construct._sample_data_batch(src, count, rng)
        times = np.cumsum(construct._sample_iats(src, count / src.window_size, rng))
        times -= times[0]
        rho = grid.LOADS[load]
        target = ref * q * k / 4 * rho
        times *= sum(int(r["output_tokens"]) for r in pairs) / target / times[-1]
        name = f"sg_v30_{split}_{j}_{client}"
        old.exp.sg.require_training_source(name)
        rows = [
            {
                "request_id": f"{name}_{i}",
                "arrival_s": round(float(t), 6),
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
            }
            for i, (t, r) in enumerate(zip(times, pairs, strict=True))
        ]
        jobs.append(
            {
                "name": name,
                "split": split,
                "client": client,
                "model": model,
                "ts": ts,
                "q": q,
                "k": k,
                "rho": rho,
                "target": target,
                "seed": seed,
                "profile": profile,
                "rows": rows,
            }
        )
    pin(root / split / "inputs.json", jobs)
    return jobs


def rollout(split, models, *, data=None, destination=None, include=None):
    folder = (destination or root) / split
    data = cases(split) if data is None else data
    a = SimpleNamespace(source=old.exp.cal.ROOT)
    jobs = []
    for k in grid.LIMITS:
        base = folder / f"k{k}"
        config = json.loads((rr.BENCH / "configs/qwen3-4b-k4.json").read_text())
        config["scheduler_pools"][0]["binding"]["max_requests"] = k
        pin(base / "memory.json", config)
        memory, _ = rr.grid._derive_pd_memory_policy(base / "memory.json", base)
        for w in data:
            if w["k"] != k:
                continue
            for i in range(w["q"]):
                ds = w["name"] + f"_l{i}"
                trace = rr.lane_trace(base, ds, w["rows"][i :: w["q"]], 1.0)
                args = rr.simulation_args(base / "pd_disagg", "pd_disagg", memory)
                args.timeout_s = 14400
                for m, fn in models.items():
                    if include and not include(w, i, m):
                        continue
                    args.max_requests = k
                    spec = old.exp.config(a, "UB" if m == "UB" else "AS")
                    if fn:
                        model = fn(w)
                        pin(folder / m / (w["name"] + ".json"), model)
                        cfg = {
                            "model": model,
                            "profile": w["profile"],
                            "handoff": "renew",
                        }
                        if m == "Explore":
                            cfg["sample_seed"] = w["seed"] * 10 + i
                        spec["phase_gate"].update(
                            prefill_uniboost=True,
                            audit_forecasts=False,
                            decode_event=cfg,
                        )
                    cell = {
                        "dataset": ds,
                        "scenario": "pd_disagg",
                        "load": "mixed",
                        "scale": 1.0,
                        "policy": m,
                        "spec": spec,
                    }
                    jobs.append((args, cell, trace))
    with ThreadPoolExecutor(int(os.getenv("SG_WORKERS", "28"))) as pool:
        futures = {pool.submit(rr.run_lane, *job): job[1] for job in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                result = f.result()
            except RuntimeError:
                for pending in futures:
                    pending.cancel()
                raise
            print(
                split,
                n,
                len(jobs),
                futures[f]["dataset"],
                futures[f]["policy"],
                result["status"],
                flush=True,
            )


if __name__ == "__main__":
    rollout(
        "teacher", {"UB": None, **{m: lambda w, m=m: study.teacher(m) for m in menu}}
    )
