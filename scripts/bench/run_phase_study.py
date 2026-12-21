"""Paired native simulations for the phase and event ablations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import run_replica_grid as rr

SOURCES = ("burstgpt2_full", "burstgpt3_full", "azure_full")
TRAIN = (144, 176, 208)
TEST = 272
FOLLOWUP = 320
CHECKPOINT = 368
BLOCK = 24
ROOT = rr.BENCH / "phase_v2"
BASELINES = ("fcfs", "v19", "uniboost")
FIXED = ("arrival", "prompt", "phase", "response")


def sources(dataset):
    rows, _ = rr.grid._load_full_trace(
        rr.BENCH / "full_source_traces" / f"{dataset}.csv", 4096, 8192)
    # Exclude all original 200 teacher requests, as in the V1 replica harness.
    return rr.split_rows(rows, 0, len(rows) - 200)


def plan(stage):
    for dataset in SOURCES:
        for scenario in rr.grid.DEFAULT_SCENARIOS:
            if stage == "teacher":
                yield dataset, scenario, 1, "high", TRAIN[0]
            elif stage.startswith("round"):
                # Two independent blocks for on-policy sampling.
                i = int(stage[-1])
                yield dataset, scenario, 1, "high", TRAIN[i]
            elif stage == "test":
                for q, load in ((1, "high"), (2, "high"), (1, "low")):
                    yield dataset, scenario, q, load, TEST
            elif stage == "followup":
                yield dataset, scenario, 1, "high", FOLLOWUP
            elif stage == "checkpoint":
                yield dataset, scenario, 1, "high", CHECKPOINT
            else:
                raise ValueError(stage)


def config(name, prior, weights=None, seed=None):
    if name in BASELINES:
        return rr.grid._policy_spec(name, {"v19": rr.ACTOR})
    cfg = {"mode": name if name in FIXED else "learned", "prior": str(prior),
           "clock": "window" if name.endswith("_window") else "event"}
    if cfg["mode"] == "learned":
        if weights is None:
            raise ValueError(f"missing weights for {name}")
        cfg["weights"] = str(weights.resolve())
        cfg["sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
        if seed is not None:
            cfg["sample_seed"] = seed
        if name.endswith("_guard"):
            cfg["min_probability"] = .60
    cfg["prior_sha256"] = hashlib.sha256(prior.read_bytes()).hexdigest()
    return {"phase_gate": cfg}


def run_stage(root, stage, methods, workers, sample_seed=None, tag=None, *,
              contexts=None, configure=None, data_provider=None):
    out = root.resolve() / (tag or stage)
    memory = rr.BENCH / "configs/qwen3-4b-k4.json"
    pd_memory, _ = rr.grid._derive_pd_memory_policy(memory, out)
    jobs = []
    for dataset, scenario, q, load, start in (plan(stage) if contexts is None else contexts):
        if data_provider is None:
            # Archived V2/V3 constructed a prior from the same trace they tested.
            # Keep their result readers, but never rebuild that prior from test data.
            from servegen_data import require_training_source
            require_training_source(dataset)
            rows, factor = sources(dataset)
            block = rows[start:start + BLOCK]
            if start < 144:
                raise ValueError("invalid historical split")
            prior = out / "configs" / f"{dataset}.json"
            prior.write_text(json.dumps([[r["input_tokens"], r["output_tokens"]]
                                         for r in rows[:144]]))
            scale = rr.grid.LOAD_SCALES[dataset][load]
        else:
            block, factor, prior, scale = data_provider(dataset, load, start)
            rows = block
        if len(block) != BLOCK:
            raise ValueError("invalid trace split")
        for lane in range(q):
            base = out / f"q{q}/lane{lane}"
            trace = rr.lane_trace(base, dataset, block[lane::q], factor)
            delay = (block[lane]["arrival_s"] - block[0]["arrival_s"]) / float(f"{scale*factor:.6f}")
            args = rr.simulation_args(base / scenario, scenario,
                                      memory if scenario == "colocated" else pd_memory)
            for name, path in methods.items():
                if name == "response" and scenario == "colocated":
                    continue
                seed = None if sample_seed is None else sample_seed + len(jobs)
                if configure is None:
                    spec = config(name, prior, path, seed)
                else:
                    spec = configure(name, path, prior, dataset, rows, start, scenario)
                    if spec is None:
                        continue
                cell = dict(dataset=dataset, scenario=scenario, scale=scale,
                            load=load, policy=name, spec=spec)
                jobs.append(((dataset, scenario, q, load, name), lane, delay, args, cell, trace))
    groups = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(rr.run_lane, *job[3:]): job[:3] for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            key, lane, delay = futures[future]
            try:
                rec = future.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                print("failed", key, lane, flush=True)
                raise
            print(stage, i, "/", len(jobs), *key, lane, rec["status"], round(rec["reward"], 6), flush=True)
            groups.setdefault(key, {})[str(lane)] = (delay, rec)
    with (out / "lanes.jsonl").open("w") as stream:
        for key in sorted(groups):
            print(json.dumps(dict(key=key, lanes=groups[key]), sort_keys=True), file=stream)
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reference", "teacher", "fixed", "imitation", "ppo",
                                     "followup", "validation", "early", "checkpoint"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.stage == "teacher":
        run_stage(a.root, "teacher", dict.fromkeys(FIXED), a.workers)
    elif a.stage == "followup":
        methods = dict.fromkeys(("v19", "uniboost"))
        methods.update(dict.fromkeys(("ppo2", "ppo2_window", "ppo2_guard"), a.root / "ppo2.npz"))
        run_stage(a.root, "followup", methods, a.workers)
    elif a.stage == "validation":
        methods = {"prompt": None, "phase": None, "bc2": a.root / "bc2.npz"}
        run_stage(a.root, "followup", methods, a.workers, tag="validation")
    elif a.stage == "early":
        methods = dict.fromkeys(("ppo1", "ppo1_window"), a.root / "ppo1.npz")
        run_stage(a.root, "followup", methods, a.workers, tag="early")
    elif a.stage == "checkpoint":
        methods = dict.fromkeys(("v19", "uniboost"))
        methods.update({name: a.root / (name.split("_")[0] + ".npz")
                        for name in ("bc2", "ppo1", "ppo1_window", "ppo2")})
        run_stage(a.root, "checkpoint", methods, a.workers)
    else:
        if a.stage == "reference":
            methods = dict.fromkeys(BASELINES)
        elif a.stage == "fixed":
            methods = dict.fromkeys(("prompt", "phase"))
        elif a.stage == "imitation":
            methods = dict.fromkeys(("bc2_window", "bc2"), a.root / "bc2.npz")
        else:
            methods = {"ppo2": a.root / "ppo2.npz"}
        run_stage(a.root, "test", methods, a.workers, tag=a.stage)

