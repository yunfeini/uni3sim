"""Frozen policies on uninterrupted arrivals and V28 matched long bursts."""

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy

import long_servegen_v28 as old
import servegen_v29 as study

root = study.root
rr = old.rr


def continuous(rows, scale):
    data = []
    for start, n, t in ((640, 24, 0.0), (664, 120, 19.75)):
        data.extend(
            dict(r, arrival_s=t + (r["arrival_s"] - rows[start]["arrival_s"]) / scale)
            for r in rows[start : start + n]
        )
    if (
        len(data) != 144
        or data[23]["arrival_s"] >= 19.75
        or len({r["request_id"] for r in data}) != 144
    ):
        raise ValueError("invalid test split")
    return data


def jobs(mode):
    folder = root / ("long" if mode == "long" else "continuous")
    policies = old.specs()
    if mode != "base":
        spec = deepcopy(policies["V28"])
        spec["phase_gate"]["decode_event"]["model"] = study.load(root / "final.json")
        policies = {"V29": spec}
    study.sim.pin(folder / (mode + "_specs.json"), policies)
    memory, _ = rr.grid._derive_pd_memory_policy(
        rr.BENCH / "configs/qwen3-4b-k4.json", folder
    )
    for source in old.sources:
        rows, _ = rr.grid._load_full_trace(
            rr.BENCH / "full_source_traces" / (source + ".csv"), 4096, 8192
        )
        for level in ("high", "low") if mode == "long" else ("high",):
            scale = rr.grid.LOAD_SCALES[source][level]
            data = (old.workload if mode == "long" else continuous)(rows, scale)
            name = source + "_" + level
            trace = rr.lane_trace(folder, name, data, 1.0)
            args = rr.simulation_args(folder / old.ref.PD, old.ref.PD, memory)
            args.timeout_s = 43200
            for m, spec in policies.items():
                cell = {
                    "dataset": name,
                    "scenario": old.ref.PD,
                    "load": level,
                    "scale": 1.0,
                    "policy": m,
                    "spec": spec,
                }
                yield (source, level, m), data, (args, cell, trace)


def run(mode):
    with ThreadPoolExecutor(12) as executor:
        futures = {
            executor.submit(rr.run_lane, *job): key for key, _, job in list(jobs(mode))
        }
        for f in as_completed(futures):
            print(futures[f], f.result()["elapsed_s"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
