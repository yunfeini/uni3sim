"""Round-robin replicas of native uni3sim, with one isolated scheduler per lane.

A PD lane is one prefill/decode pair. Scale applies to the entire stream.
Each evaluation slice excludes every request used in the original teacher grid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_full_dataset_compare as grid

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "experiment_logs/serving/policy_bench"
ACTOR = ROOT.parent / "DBS/runs_rl/gauss8_v19/np"


def split_rows(rows, start, count, teacher_count=200):
    n = len(rows)
    if not 1 < teacher_count < n or start < 0 or count < 2:
        raise ValueError("invalid split")
    used = {round(i * (n - 1) / (teacher_count - 1)) for i in range(teacher_count)}
    remaining = [r for i, r in enumerate(rows) if i not in used]
    selected = remaining[start:start + count]
    if len(selected) != count:
        raise ValueError("held-out slice too short")
    # The selected rows are consecutive in the remaining stream.
    return selected, n / len(remaining)


def simulation_args(out, scenario, memory):
    return argparse.Namespace(
        repo_root=str(ROOT), python=str(ROOT / ".venv-vllm011/bin/python"),
        model=str(ROOT / "configs/model/qwen3-4b.json"),
        hardware_config=str(ROOT / "configs/hardware/nvidia_a800.yaml"),
        prediction_method="roofline", execution_mode="fast",
        max_requests=4, max_model_len=8192, max_batched_tokens=8192,
        rate_tokens_s=250., window_sec=10., force=False, timeout_s=1800,
        actor_npz=str(ACTOR / "actor.npz"),
        actor_sidecar=str(ACTOR / "actor_sidecar.json"),
        memory_policy=str(memory), scenario=scenario, out_dir=str(out))


def lane_trace(out, dataset, rows, factor):
    offset = rows[0]["arrival_s"]
    local = [dict(r, arrival_s=r["arrival_s"] - offset) for r in rows]
    path = out / "traces" / (dataset + ".csv")
    sha = grid._write_trace(path, local)
    inputs = sum(r["input_tokens"] for r in rows)
    outputs = sum(r["output_tokens"] for r in rows)
    adjustments = [r.get("adjusted_tokens", 0) for r in rows]
    meta = dict(requests=len(rows), input_tokens_total=inputs,
                output_tokens_total=outputs, adjusted_requests=sum(x > 0 for x in adjustments),
                adjusted_tokens=sum(adjustments),
                mean_total_tokens=(inputs + outputs) / len(rows),
                sample_load_factor=factor)
    return path, sha, meta


def run_lane(args, cell, trace):
    path, sha, meta = trace
    stem = f"{cell['dataset']}_s{cell['scale']:g}_{cell['policy']}"
    root = Path(args.out_dir) / cell["dataset"]
    final = root / "results" / f"{stem}.json"
    if final.exists() and not args.force:
        config, policy = grid._policy_config_and_policy(args, cell["spec"])
        argv = grid._runner_argv(args, path, sha, cell["scale"] * meta["sample_load_factor"],
                                 policy, config, final.with_name(f".{stem}.tmp.json"))
        with (root / "logs" / f"{stem}.log").open() as log:
            if log.readline().strip() != " ".join(argv):
                raise ValueError(f"cache configuration mismatch: {final}")
    rec = grid._run_cell(args, cell["dataset"], cell, meta, path, sha)
    if rec["status"] not in ("ok", "cached"):
        raise RuntimeError(rec["error"])
    if (rec["metrics"]["completed_requests"] != meta["requests"]
            or any(v["last_error"] for v in rec["pool_policy_stats"].values())):
        raise RuntimeError(f"invalid simulation: {rec['result_json']}")
    return rec


def collect(out, datasets, queues, loads, policies, start, count, workers, gate=None, guard_sjf=False):
    memory = BENCH / "configs/qwen3-4b-k4.json"
    pd_memory, _ = grid._derive_pd_memory_policy(memory, out)
    tasks = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset in datasets:
            source = BENCH / "full_source_traces" / (dataset + ".csv")
            full, _ = grid._load_full_trace(source, 4096, 8192)
            rows, factor = split_rows(full, start, count)
            if gate:
                import train_expert_gate as training
                profile = training.calibration(dataset)
            for q in queues:
                if not 1 <= q <= count // 2:
                    raise ValueError("need at least two requests per queue")
                for lane in range(q):
                    local = rows[lane::q]
                    base = out / f"q{q}/lane{lane}"
                    trace = lane_trace(base, dataset, local, factor)
                    for scenario in grid.DEFAULT_SCENARIOS:
                        args = simulation_args(base / scenario, scenario,
                            memory if scenario == "colocated" else pd_memory)
                        for load in loads:
                            for policy in policies:
                                if gate:
                                    x = training.context(profile, scenario,
                                                         grid.LOAD_SCALES[dataset][load], q)
                                    spec = training.gate_spec(gate, x)
                                    if guard_sjf:
                                        spec["expert_gate"]["guard_sjf"] = True
                                else:
                                    spec = grid._policy_spec(policy, {"v19": ACTOR})
                                cell = dict(dataset=dataset, scenario=scenario,
                                            load=load, scale=grid.LOAD_SCALES[dataset][load],
                                            policy=policy, spec=spec)
                                key = (dataset, scenario, q, load, policy)
                                offset = (local[0]["arrival_s"] - rows[0]["arrival_s"])
                                # The simulator CLI receives the scale rounded to six places.
                                delay = offset / float(f"{cell['scale'] * factor:.6f}")
                                tasks[pool.submit(run_lane, args, cell, trace)] = key, lane, delay
        groups = {}
        for i, future in enumerate(as_completed(tasks), 1):
            key, lane, delay = tasks[future]
            rec = future.result()
            print(i, "/", len(tasks), key, lane, rec["status"], rec["elapsed_s"], flush=True)
            groups.setdefault(key, {})[lane] = (delay, rec)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--datasets", default="burstgpt2_full,burstgpt3_full,azure_full")
    p.add_argument("--queues", default="1,2")
    p.add_argument("--loads", default="low,high")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--gate", type=Path, help="evaluate one BC/PPO checkpoint")
    p.add_argument("--guard-sjf", action="store_true",
                   help="fall back to arrival order until conditional MAE beats global MAE")
    p.add_argument("--policies", default=",".join(grid.DEFAULT_POLICIES))
    a = p.parse_args()
    queues = [int(q) for q in a.queues.split(",")]
    if len(queues) != len(set(queues)) or min(queues) < 1 or a.workers < 1:
        p.error("need positive worker and distinct positive queue counts")
    if a.guard_sjf and not a.gate:
        p.error("--guard-sjf requires --gate")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = out / "split.json"
    settings = dict(start=a.start, count=a.count, excluded=200)
    policies = a.policies.split(",")
    for values in (policies, a.datasets.split(","), a.queues.split(","), a.loads.split(",")):
        if len(values) != len(set(values)) or not all(values):
            p.error("duplicate or empty grid value")
    if not set(policies) <= set(grid.DEFAULT_POLICIES):
        p.error("unknown baseline")
    if not set(a.datasets.split(",")) <= {d for d in grid.DATASETS if d.endswith("_full")}:
        p.error("unknown full dataset")
    if not set(a.loads.split(",")) <= set(grid.LOAD_LEVELS):
        p.error("unknown load level")
    if a.gate:
        settings["gate_sha"] = hashlib.sha256(a.gate.read_bytes()).hexdigest()
        if a.guard_sjf:
            settings["guard_sjf"] = True
        policies = [a.gate.stem + ("_guard" if a.guard_sjf else "")]
    split = json.dumps(settings)
    if spec.exists() and spec.read_text() != split:
        p.error("output directory already used for another split")
    spec.write_text(split)
    groups = collect(out, a.datasets.split(","), queues,
                     a.loads.split(","), policies, a.start, a.count, a.workers, a.gate, a.guard_sjf)
    with (out / "lanes.jsonl").open("w") as stream:
        for key in sorted(groups):
            print(json.dumps(dict(key=key, lanes=groups[key])), file=stream)


if __name__ == "__main__":
    main()
