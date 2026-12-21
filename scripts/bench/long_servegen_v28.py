"""Frozen, stateful 12-burst evaluation. No policy resets between bursts."""

import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

import external_servegen_v20 as harness
import servegen_v28 as study

ref = harness.ref
rr = ref.rr
root = study.root / "long"
methods = ("uniboost", "V25", "V27", "V28")
sources = ("azure_full", "burstgpt2_full", "burstgpt3_full")
start = 256
size = 24
blocks = 12
warm = 2


def specs():
    v27 = study.prev.ROOT
    profile = json.loads((v27 / "azure_snapshot/external_profile.json").read_text())
    models = [
        study.prev.prev.start(),
        json.loads((v27 / "final.json").read_text()),
        json.loads((study.root / "final.json").read_text()),
    ]
    specs = {
        "uniboost": dict(rr.grid._policy_spec("uniboost", {}), audit_pd_paths=True)
    }
    for name, model in zip(methods[1:], models, strict=True):
        _, _, spec = harness.learn.table.run.old.study.stream(
            SimpleNamespace(source=harness.exp.cal.ROOT), 0, {"rows": []}, "US"
        )
        spec["audit_pd_paths"] = True
        spec["phase_gate"].update(
            audit_forecasts=False,
            decode_event={
                "model": model,
                "profile": profile,
                "limit": 3,
                "handoff": "renew",
            },
        )
        specs[name] = spec
    study.prev.pin(root / "policies.json", specs)
    return specs


def workload(rows, scale):
    result = []
    t = 0.0
    for j in range(blocks):
        part = rows[start + j * size : start + (j + 1) * size]
        result.extend(
            dict(r, arrival_s=t + (r["arrival_s"] - part[0]["arrival_s"]) / scale)
            for r in part
        )
        t += 10 * max(1, math.ceil((result[-1]["arrival_s"] - t + 0.001) / 10))
    if len({r["request_id"] for r in result}) != blocks * size:
        raise ValueError("incomplete or duplicate stream")
    return result


def jobs():
    policies = specs()
    memory, _ = rr.grid._derive_pd_memory_policy(
        rr.BENCH / "configs/qwen3-4b-k4.json", root
    )
    for source in sources:
        rows, _ = rr.grid._load_full_trace(
            rr.BENCH / "full_source_traces" / (source + ".csv"), 4096, 8192
        )
        for load in ("high", "low"):
            scale = rr.grid.LOAD_SCALES[source][load]
            data = workload(rows, scale)
            name = source + "_" + load
            trace = rr.lane_trace(root, name, data, 1.0)
            args = rr.simulation_args(root / ref.PD, ref.PD, memory)
            args.timeout_s = 43200
            for method, spec in policies.items():
                cell = {
                    "dataset": name,
                    "scenario": ref.PD,
                    "load": load,
                    "scale": 1.0,
                    "policy": method,
                    "spec": spec,
                }
                yield (source, load, method), data, (args, cell, trace)


def run():
    tasks = list(jobs())
    failed = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        pending = {pool.submit(rr.run_lane, *job): key for key, _, job in tasks}
        for f in as_completed(pending):
            if f.exception():
                failed.append(pending[f])
                print("FAILED", pending[f], f.exception(), flush=True)
            else:
                print("DONE", pending[f], f.result()["elapsed_s"], flush=True)
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    run()
