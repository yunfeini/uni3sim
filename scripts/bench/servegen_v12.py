"""Long-lived, periodically bursty, native PD experiments with fixed estimator."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import servegen_v11 as old

cal, sg = old.cal, old.sg
rr = old.PHASE.rr
ROOT = old.ROOT.with_name("servegen_v12")
N = 12
WARM, WINDOWS = 12, 24
PERIOD = 10
# New IDs are disjoint from V4/V5, V8 and V9.
EXTRA = {
    "teacher": [
        ("m-large", 119, 810000),
        ("m-large", 129, 838200),
        ("m-large", 53, 823800),
        ("m-large", 46, 603000),
        ("m-large", 74, 678600),
        ("m-large", 131, 65400),
    ],
    "validation": [
        ("m-large", 86, 145800),
        ("m-large", 11, 845400),
        ("m-large", 158, 259800),
        ("m-large", 92, 282600),
        ("m-large", 47, 885600),
        ("m-large", 111, 1187400),
    ],
}
METHODS = ("UB", "SA", "SS")
PD = old.sim.PD


def entries():
    splits = cal.manifest()
    previous = {c for group in splits.values() for _, c, _, _ in group}
    for v in (8, 9):
        rows = json.loads(
            Path(__file__).with_name(f"servegen_windows_v{v}.json").read_text()
        )
        for g in rows.values() if isinstance(rows, dict) else [rows]:
            previous.update(e[1] for e in g)
    previous.update(e[1] for g in sg.WINDOWS.values() for e in g)
    extra = [e[1] for g in EXTRA.values() for e in g]
    if len(set(extra)) != len(extra) or previous.intersection(extra):
        raise ValueError("overlap")
    return {
        k: ([e[:3] for e in splits["teacher"]] if k == "teacher" else []) + g
        for k, g in EXTRA.items()
    }


def stream(split, model, c, ts):
    sys.path.insert(0, str(sg.SERVEGEN))
    from servegen import construct

    w, meta = sg.window(model, c, ts)
    seed = 120000 + c
    rng = np.random.RandomState(seed)
    x = np.arange(len(w.dataset["input_tokens"])) @ w.dataset["input_tokens"]
    y = np.arange(len(w.dataset["output_tokens"])) @ w.dataset["output_tokens"]
    rows = []
    levels = []
    for j in range(WINDOWS):
        if j % 2 == 0:
            levels.extend(rng.permutation(["low", "high"]).tolist())
        strength = cal.LOADS[levels[j]]
        pairs = construct._sample_data_batch(w, N, rng)
        gaps = construct._sample_iats(w, N / w.window_size, rng)
        dt = np.cumsum(gaps) / w.window_size * N * x / 30000 / strength
        if len(dt) != N or not np.isfinite(dt).all() or dt[-1] >= PERIOD:
            raise ValueError("invalid burst")
        for i, (t, r) in enumerate(zip(dt - dt[0], pairs, strict=True)):
            a, b = int(r["input_tokens"]), int(r["output_tokens"])
            if min(a, b) < 1 or a > 4096 or a + b > 8192:
                raise ValueError((c, a, b))
            rows.append(
                {
                    "request_id": f"sg_{c}_{j:02d}_{i:02d}",
                    "arrival_s": round(j * PERIOD + t, 6),
                    "input_tokens": a,
                    "output_tokens": b,
                }
            )
    return dict(
        **meta,
        seed=seed,
        split=split,
        levels=levels,
        mean_x=x,
        mean_y=y,
        rows=rows,
        sampler=sg.sha(Path(construct.__file__)),
    )


def prepare(a):
    old.sim.lock(a.source)
    data = {c: stream(k, m, c, t) for k, g in entries().items() for m, c, t in g}
    cal.pin(a.root / "paired_streams.json", data)
    return data


def config(a, method):
    spec = old.config(a, "uniboost" if method in ("UB", "U0") else method)
    if method == "U0":
        spec["freeze_uniboost"] = True
    spec["audit_pd_paths"] = True
    return spec


def run_one(root, memory, trace, ds, method, spec, *, min_updates=WINDOWS - 1):
    args = rr.simulation_args(root / PD, PD, memory)
    args.timeout_s = 3600
    cell = {
        "dataset": ds,
        "scenario": PD,
        "policy": method,
        "spec": spec,
        "load": "mixed",
        "scale": 1.0,
    }
    rec = rr.run_lane(args, cell, trace)
    raw = json.loads(Path(rec["result_json"]).read_text())
    pools = rr.grid.policy_stats_by_pool(raw)
    if len(pools["prefill-0"]["pd_paths"]) != trace[2]["requests"]:
        raise ValueError("incomplete paths")
    if method in ("UB", "U0"):
        for p in pools.values():
            windows = p["window_records"]
            if (
                len(windows) < min_updates
                or p["gamma"] != windows[-1]["gamma"]
                or not all("gamma_samples" in r for r in windows)
            ):
                raise ValueError("missing gamma observations")
            if (method == "UB") != (p["gamma"] != 0.1):
                raise ValueError("incorrect gamma control")
    return rec


def simulate(a):
    data = prepare(a)
    memory, _ = rr.grid._derive_pd_memory_policy(
        rr.BENCH / "configs/qwen3-4b-k4.json", a.root
    )
    order = sorted(
        data, key=lambda c: (data[c]["split"] == "teacher", data[c]["mean_y"])
    )
    if a.clients:
        order = [int(c) for c in a.clients.split(",")]
    traces = {}
    for c in order:
        ds = f"sg_v12_{c}"
        sg.require_training_source(ds)
        traces[c] = rr.lane_trace(a.root, ds, data[c]["rows"], 1.0)
    jobs = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for method in a.methods.split(","):
            for c in order:
                if method == "U0" and data[c]["split"] == "teacher":
                    continue
                ds = f"sg_v12_{c}"
                jobs[
                    pool.submit(
                        run_one,
                        a.root,
                        memory,
                        traces[c],
                        ds,
                        method,
                        config(a, method),
                    )
                ] = (c, method)
        failures = []
        for i, f in enumerate(as_completed(jobs)):
            if f.exception() is None:
                rec = f.result()
                print(
                    i + 1,
                    len(jobs),
                    jobs[f],
                    rec["status"],
                    rec["elapsed_s"],
                    flush=True,
                )
            else:
                error = f.exception()
                print("FAILED", jobs[f], str(error)[-350:], flush=True)
                failures.append(jobs[f])
        if failures:
            raise RuntimeError(failures)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--clients")
    p.add_argument("--methods", default=",".join((*METHODS, "U0")))
    a = p.parse_args()
    a.root = a.root.resolve()
    a.source = a.source.resolve()
    return a


if __name__ == "__main__":
    simulate(options())
