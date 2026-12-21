"""Replay a fixed continuous cohort at three offered rates on independent PD pairs."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import run_replica_grid as rr

ROOT = rr.BENCH / "pd_queue_relative_v1"
BASE = rr.BENCH / "servegen_v29/continuous"
CAP = {"azure_full": 700, "burstgpt2_full": 800, "burstgpt3_full": 430}
LOADS = {"low": 0.6, "medium": 1.6, "high": 4.8}
QUEUES = (1, 2, 4)
METHODS = ("fcfs", "sjf", "srpt", "uniboost", "V25", "V27", "V28", "V29")


def offered(ds, q, k, load):
    """Nominal aggregate output tokens/s, anchored at one K=4 PD pair."""
    if q not in QUEUES or k not in LIMITS:
        raise ValueError((q, k))
    return CAP[ds] * (q * k / 4) * LOADS[load]


def streams(k):
    for ds in CAP:
        rows, _ = rr.grid._load_full_trace(
            rr.BENCH / f"full_source_traces/{ds}.csv", 4096, 8192
        )
        data = rows[640:784]
        assert len(data) == len({r["request_id"] for r in data}) == 144
        duration = data[-1]["arrival_s"] - data[0]["arrival_s"]
        tokens = sum(r["output_tokens"] for r in data)
        for q in QUEUES:
            for i in range(q):
                lane = data[i::q]
                for load in LOADS:
                    scale = round(duration * offered(ds, q, k, load) / tokens, 6)
                    delay = (lane[0]["arrival_s"] - data[0]["arrival_s"]) / scale
                    yield ds, q, i, load, scale, delay, lane


LIMITS = (2, 4, 8)


def directory(k):
    return ROOT if k == 4 else ROOT / f"k{k}"


def jobs(k):
    folder = directory(k)
    folder.mkdir(exist_ok=True, parents=True)
    config = json.loads((rr.BENCH / "configs/qwen3-4b-k4.json").read_text())
    config["scheduler_pools"][0]["binding"]["max_requests"] = k
    source = rr.BENCH / f"configs/qwen3-4b-k{k}.json"
    if k == 2:
        source = folder / "qwen3-4b-k2.json"
        source.write_text(json.dumps(config, indent=2))
    assert json.loads(source.read_text()) == config
    memory, _ = rr.grid._derive_pd_memory_policy(source, folder)
    specs = {m: rr.grid._policy_spec(m, {}) for m in METHODS[:3]}
    for file in ("base_specs.json", "continuous_specs.json"):
        specs.update(json.loads((BASE / file).read_text()))
    for ds, q, i, load, scale, delay, lane in streams(k):
        name = f"{ds}_q{q}_l{i}_{load}"
        trace = rr.lane_trace(folder, name, lane, 1.0)
        args = rr.simulation_args(folder / "pd_disagg", "pd_disagg", memory)
        args.max_requests = k
        args.timeout_s = 21600
        args.audit_pd_paths = True
        for m in METHODS:
            spec = dict(specs[m])
            spec.pop("audit_pd_paths", None)
            cell = {
                "dataset": name,
                "scenario": args.scenario,
                "load": load,
                "scale": scale,
                "policy": m,
                "spec": spec,
            }
            yield (k, name, m), (args, cell, trace)


if __name__ == "__main__":
    os.environ.setdefault("UNI3SIM_ALLOCATOR_TIMEOUT_S", "1200")
    import sys

    selected = [int(x) for x in sys.argv[1:]] or list(LIMITS)
    assert set(selected) <= set(LIMITS)
    plan = {key: job for k in selected for key, job in jobs(k)}
    # Interleave limits and sources to expose coverage early on resumed runs.
    plan = dict(
        sorted(
            plan.items(),
            key=lambda entry: (
                entry[0][1].split("_q")[1],
                entry[0][0],
                entry[0][1],
                entry[0][2],
            ),
        )
    )
    errors = []
    with ThreadPoolExecutor(int(os.getenv("SWEEP_WORKERS", "15"))) as pool:
        tasks = {pool.submit(rr.run_lane, *job): key for key, job in plan.items()}
        for n, t in enumerate(as_completed(tasks), 1):
            try:
                r = t.result()
                print(n, tasks[t], r["status"], r["elapsed_s"], flush=True)
            except (OSError, RuntimeError, ValueError) as exc:
                print(n, tasks[t], repr(exc)[:400], flush=True)
                errors.append(tasks[t])
                if n == len(errors) == 4:
                    for f in tasks:
                        f.cancel()
                    break
    if errors:
        raise RuntimeError(errors)
