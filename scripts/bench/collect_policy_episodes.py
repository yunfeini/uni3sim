#!/usr/bin/env python3
"""Collect per-window policy episodes from the uni3sim vLLM simulator.

Each episode is a short trace slice (capped output tokens) replayed through
the real pinned vLLM 0.11 CPU Scheduler with the v10 policy.  Two modes:

  collect  run the fixed-knob archetypes (a0 FCFS-like, a1 size-boost
           SJF-like, a2 attained-boost SRPT-like) and record the actor
           observation vector the policy controller built in every window;
  eval     run actor bundles (actor.npz + actor_sidecar.json) through the
           same episodes for comparison.

Outputs under ``--out-dir``: ``episodes/<context>_s<scale>.csv`` trace
slices, ``results/*.json`` raw payloads, ``episodes.jsonl`` one record per
run (reward, metrics, decoded knobs, window observations) and
``episodes_summary.csv``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

POLICIES = ("fcfs", "sjf", "srpt", "v10", "uniboost")

ARCHETYPES = {
    "a0": {"gamma_fix": 0.05, "cap": 1.0, "tau": 1.0, "preempt": False},
    "a1": {"gamma_fix": 0.05, "cap": 200.0, "tau": 10.0, "preempt": False},
    "a2": {"gamma_fix": 5.0, "cap": 10000.0, "tau": 1.0, "preempt": True},
    # DistBoost baseline: prefill boost on known prompt length, decode FCFS.
    "uniboost": {"policy": "uniboost", "preempt": True},
    # Ablation: the same boost with DBS ``use_memguard=False``.
    "uniboost_nomg": {"policy": "uniboost", "preempt": True,
                      "use_memguard": False},
    # Literal reference baselines (same episode protocol).
    "fcfs": {"policy": "fcfs"},
    "sjf": {"policy": "sjf"},
    "srpt": {"policy": "srpt"},
}

_READER = {
    "--trace-format": "csv",
    "--trace-time-unit": "s",
    "--trace-arrival-field": "arrival_s",
    "--trace-input-tokens-field": "input_tokens",
    "--trace-output-tokens-field": "output_tokens",
    "--trace-prefix-hit-tokens-field": "prefix_hit_tokens",
    "--trace-request-id-field": "request_id",
    "--trace-success-filter-mode": "field_equals",
    "--trace-success-field": "success",
    "--trace-success-value-json": '"1"',
    "--trace-success-provenance": "collect_policy_episodes.py emits success=1",
}


def _distribution_stats(distribution):
    if not isinstance(distribution, dict):
        return {}
    if distribution.get("availability") != "available":
        return {}
    quantiles = distribution["quantiles"]
    by_percentile = dict(zip(quantiles["percentiles"], quantiles["values_s"]))
    values = distribution["empirical_cdf"]["values_s"]
    probs = distribution["empirical_cdf"]["cumulative_probabilities"]
    mean = 0.0
    prior = 0.0
    for value, probability in zip(values, probs):
        mean += value * (probability - prior)
        prior = probability
    return {"mean_s": mean, "p50_s": by_percentile.get(50),
            "p99_s": by_percentile.get(99)}


def _as_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def policy_stats_by_pool(payload) -> dict:
    """Return per-pool controller stats from ``scheduler_runtime``."""
    runtime = payload.get("scheduler_runtime") or {}
    stats = {}
    for pool_name, entry in runtime.items():
        if not isinstance(entry, dict):
            continue
        policy_stats = entry.get("scheduling_policy")
        if isinstance(policy_stats, dict):
            stats[str(pool_name)] = policy_stats
    return stats


def aggregate_policy_stats(payload) -> dict:
    """Collapse per-pool controller stats into one summary dict.

    Colocated runs have a single ``main`` pool and return its stats verbatim.
    PD runs have independent ``prefill-*``/``decode-*`` controllers: counters
    are summed and the remaining scalar knobs fall back to the first pool.
    """
    by_pool = policy_stats_by_pool(payload)
    if not by_pool:
        return {}
    if "main" in by_pool:
        return by_pool["main"]
    combined = {}
    for stats in by_pool.values():
        for key in ("preemptions", "quota_used", "windows_finalized",
                    "decisions"):
            value = _as_number(stats.get(key))
            if value is not None:
                combined[key] = combined.get(key, 0.0) + value
    first = next(iter(by_pool.values()))
    for key in ("policy", "predictor_mode", "predictor", "gamma", "cap",
                "tau", "preempt", "last_preempt", "last_error"):
        if key not in combined and key in first:
            combined[key] = first[key]
    return combined


def reward_from_payload(payload, *, requests, k, rate, service_scale_s,
                        weights=None):
    """Negative weighted latency/robustness score (DBS v19 weights subset)."""
    metrics = payload.get("metrics") or {}
    dist = metrics.get("latency_distributions") or {}
    e2e = _distribution_stats(dist.get("latency_s"))
    ttft = _distribution_stats(dist.get("ttft_s"))
    tpot = _distribution_stats(dist.get("tpot_s"))
    policy_stats = aggregate_policy_stats(payload)
    summary = ((payload.get("scheduler_progress") or {}).get("summary") or {})
    completed = _as_number(summary.get("completed_requests")) or 0.0
    preemptions = _as_number(policy_stats.get("preemptions")) or 0.0
    out_tps = _as_number(metrics.get("output_token_throughput_per_s")) or 0.0
    req_tps = _as_number(metrics.get("request_throughput_per_s")) or 0.0
    scale = max(float(service_scale_s), 1e-6)
    mean_n = (e2e.get("mean_s") or 0.0) / scale
    p99_n = (e2e.get("p99_s") or 0.0) / scale
    unfinished = 1.0 - completed / max(float(requests), 1.0)
    preempt_rate = preemptions / max(completed, 1.0)
    util = out_tps / max(float(k) * float(rate), 1e-9)
    w = {"mean": 3.0, "p99": 0.5, "unfinished": 5.0,
         "preemptions": 0.2, "throughput": 0.5}
    if weights:
        w.update({key: float(value) for key, value in weights.items()
                  if key in w})
    components = {
        "e2e_mean_n": w["mean"] * mean_n,
        "e2e_p99_n": w["p99"] * p99_n,
        "unfinished": w["unfinished"] * unfinished,
        "preemptions": w["preemptions"] * preempt_rate,
        "throughput": -w["throughput"] * util,
    }
    return -sum(components.values()), components, {
        "e2e_mean_s": e2e.get("mean_s"),
        "e2e_p50_s": e2e.get("p50_s"),
        "e2e_p99_s": e2e.get("p99_s"),
        "ttft_mean_s": ttft.get("mean_s"),
        "ttft_p50_s": ttft.get("p50_s"),
        "ttft_p99_s": ttft.get("p99_s"),
        "tpot_mean_s": tpot.get("mean_s"),
        "tpot_p50_s": tpot.get("p50_s"),
        "tpot_p99_s": tpot.get("p99_s"),
        "preemptions": preemptions,
        "completed_requests": completed,
        "request_throughput_per_s": req_tps,
        "output_token_throughput_per_s": out_tps,
        "utilization": util,
        "windows_finalized": _as_number(policy_stats.get("windows_finalized")),
    }


def _read_block(path: Path, block_size: int, contexts: int, output_cap: int):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: float(row["arrival_s"]))
    if len(rows) < block_size:
        raise SystemExit(f"{path} has {len(rows)} rows < {block_size}")
    last = len(rows) - block_size
    starts = [0] if contexts == 1 else [
        round(index * last / (contexts - 1)) for index in range(contexts)]
    slices = []
    for index, start in enumerate(starts):
        chunk = rows[start:start + block_size]
        base = float(chunk[0]["arrival_s"])
        out = []
        for row_index, row in enumerate(chunk):
            out.append({
                "arrival_s": float(row["arrival_s"]) - base,
                "input_tokens": int(float(row["input_tokens"])),
                "output_tokens": min(int(float(row["output_tokens"])),
                                     output_cap),
                "prefix_hit_tokens": 0,
                "request_id": f"{path.stem}:c{index:02d}:{row_index:04d}",
                "success": 1,
            })
        slices.append(out)
    return slices


def _write_trace(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arrival_s", "input_tokens", "output_tokens",
                         "prefix_hit_tokens", "request_id", "success"])
        for row in rows:
            writer.writerow([f"{row['arrival_s']:.6f}", row["input_tokens"],
                             row["output_tokens"], 0, row["request_id"], 1])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _policy_config(args, archetype, actor_dir, record_windows):
    config = {
        "predictor_json": str(args.predictor_json),
        "rate_tokens_s": args.rate_tokens_s,
        "window_sec": args.window_sec,
    }
    if actor_dir is not None:
        config["actor_npz"] = str(Path(actor_dir) / "actor.npz")
        config["actor_sidecar"] = str(Path(actor_dir) / "actor_sidecar.json")
    elif args.actor_npz and args.actor_sidecar:
        # Fixed-knob runs still carry the actor bundle: the provider builds
        # the 147-dim observation (and normalizer) the learned actor sees.
        config["actor_npz"] = str(args.actor_npz)
        config["actor_sidecar"] = str(args.actor_sidecar)
    if archetype in ARCHETYPES:
        config.update(ARCHETYPES[archetype])
    if record_windows:
        config["record_windows"] = True
    return config


def _runner_argv(args, trace_path, trace_sha, scale, config, result_path):
    config = dict(config)
    policy = str(config.pop("policy", "v10"))
    argv = [
        sys.executable,
        str(Path(args.repo_root) / "scripts" / "run_serving_simulation.py"),
        "--production-trace", str(trace_path),
        "--trace-source-sha256", trace_sha,
        "--model", args.model,
        "--hardware-config", args.hardware_config,
        "--deployment", "colocated",
        "--backend", "vllm",
        "--vllm-scheduler-version", "0.11.0",
        "--prediction-method", args.prediction_method,
        "--collective-backend", "analytical_roofline_v1",
        "--launch-policy", "analytical_launch",
        "--execution-mode", args.execution_mode,
        "--attention-kv-layout", "paged_varlen",
        "--attention-kv-distribution", "uniform",
        "--prefix-cache-mode", "trace",
        "--trace-replay-mode", "arrival_rate_scale",
        "--trace-arrival-rate-scale", f"{scale:.6f}",
        "--max-requests", str(args.max_requests),
        "--max-batched-tokens", str(args.max_batched_tokens),
        "--scheduler-pipeline-depth", "1",
        "--kv-block-size-tokens", "16",
        "--max-model-len", str(args.max_model_len),
        "--prefill-tp-size", "1",
        "--prefill-pp-size", "1",
        "--runtime-memory-policy", args.memory_policy,
        "--quiet",
        "--output", str(result_path),
        "--scheduling-policy", policy,
    ]
    if policy != "fcfs":
        # The fcfs scheduler rejects any policy config (including {}).
        argv.extend(("--scheduling-policy-config",
                     json.dumps(config, sort_keys=True)))
    for flag, value in _READER.items():
        argv.extend((flag, value))
    return argv


def _run_cell(args, cell, trace_path, trace_sha, config, result_path,
              log_path):
    if result_path.is_file() and not args.force:
        payload = json.loads(result_path.read_text())
        return payload, 0.0, "cached"
    argv = _runner_argv(args, trace_path, trace_sha, cell["scale"], config,
                        result_path)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(argv) + "\n\n")
        log.flush()
        completed = subprocess.run(argv, cwd=args.repo_root, stdout=log,
                                   stderr=subprocess.STDOUT,
                                   timeout=args.timeout_s)
    elapsed = round(time.time() - started, 1)
    if completed.returncode != 0:
        return None, elapsed, f"exit code {completed.returncode}; see {log_path}"
    if not result_path.is_file():
        return None, elapsed, f"missing result payload {result_path}"
    return json.loads(result_path.read_text()), elapsed, "ok"


def _actor_specs(spec):
    actors = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, directory = part.partition("=")
        if not directory:
            raise SystemExit(f"--actors expects name=dir, got {part!r}")
        actors[name.strip()] = directory.strip()
    return actors


def main(argv=None):
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces-dir",
                        default=str(repo_root / "experiment_logs/serving/"
                                    "policy_bench/traces"))
    parser.add_argument("--source", default="burstgpt3")
    parser.add_argument("--block-index", type=int, default=0)
    parser.add_argument("--out-dir",
                        default=str(repo_root / "experiment_logs/serving/"
                                    "policy_bench/univ1"))
    parser.add_argument("--contexts", type=int, default=6)
    parser.add_argument("--context-size", type=int, default=24)
    parser.add_argument("--output-cap", type=int, default=128)
    parser.add_argument("--scales", default="1.5,3.0")
    parser.add_argument("--archetypes", default="a0,a1,a2")
    parser.add_argument("--actors", default="",
                        help="comma list name=dir with actor.npz sidecar")
    parser.add_argument(
        "--actor-npz",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np/actor.npz")
    parser.add_argument(
        "--actor-sidecar",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np/"
                "actor_sidecar.json")
    parser.add_argument("--mode", default="eval",
                        choices=("collect", "eval"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rate-tokens-s", type=float, default=250.0)
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--max-requests", type=int, default=8)
    parser.add_argument("--max-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--execution-mode", default="fast",
                        choices=("accelerated", "reference", "fast"))
    parser.add_argument("--prediction-method", default="roofline",
                        choices=("roofline", "midlayer", "pipeweave",
                                 "roofline_span_floor"))
    parser.add_argument("--model",
                        default=str(repo_root / "configs/model/qwen3-4b.json"))
    parser.add_argument(
        "--hardware-config",
        default=str(repo_root / "configs/hardware/nvidia_a800.yaml"))
    parser.add_argument(
        "--memory-policy",
        default=str(repo_root / "experiment_logs/serving/policy_bench/"
                    "configs/qwen3-4b-k8.json"))
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument("--repo-root", default=str(repo_root),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.mode == "collect":
        from servegen_data import require_training_source
        require_training_source(args.source)

    manifest = json.loads((Path(args.traces_dir) / "manifest.json").read_text())
    block = next((row for row in manifest["blocks"]
                  if row["source"] == args.source
                  and row["block_index"] == args.block_index), None)
    if block is None:
        raise SystemExit(f"no block {args.source}/{args.block_index}")
    block_csv = Path(args.traces_dir) / block["trace_csv"]
    predictor_src = Path(args.traces_dir) / block["predictor_json"]

    out_dir = Path(args.out_dir)
    results_dir = out_dir / "results"
    logs_dir = out_dir / "logs"
    traces_out = out_dir / "episodes"
    for directory in (results_dir, logs_dir, traces_out):
        directory.mkdir(parents=True, exist_ok=True)
    predictor_json = out_dir / "predictor.json"
    if not predictor_json.is_file():
        predictor_json.write_bytes(predictor_src.read_bytes())
    args.predictor_json = predictor_json

    slices = _read_block(block_csv, args.context_size, args.contexts,
                         args.output_cap)
    scales = [float(part) for part in args.scales.split(",")]
    archetypes = [part.strip() for part in args.archetypes.split(",")
                  if part.strip()]
    actors = _actor_specs(args.actors)
    if args.mode == "collect":
        variants = [(name, None) for name in archetypes]
    else:
        if not actors:
            raise SystemExit("--mode eval needs --actors name=dir")
        variants = list(actors.items())

    cells = []
    for context_index, rows in enumerate(slices):
        mean_total = sum(row["input_tokens"] + row["output_tokens"]
                         for row in rows) / len(rows)
        trace_path = traces_out / f"{args.source}_b{args.block_index}" \
                                  f"_c{context_index:02d}.csv"
        trace_sha = _write_trace(trace_path, rows)
        for scale in scales:
            for name, actor_dir in variants:
                cells.append({
                    "context": f"c{context_index:02d}", "scale": scale,
                    "name": name, "actor_dir": actor_dir,
                    "trace_path": trace_path, "trace_sha": trace_sha,
                    "requests": len(rows), "mean_total": mean_total,
                })
    if args.limit:
        cells = cells[:args.limit]
    print(f"{len(cells)} runs: {len(slices)} contexts x {len(scales)} scales "
          f"x {len(variants)} variants", flush=True)

    jsonl_path = out_dir / ("episodes.jsonl" if args.mode == "collect"
                            else "eval.jsonl")
    summary_path = out_dir / ("episodes_summary.csv" if args.mode == "collect"
                              else "eval_summary.csv")
    summary_rows = []
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for index, cell in enumerate(cells, start=1):
            cell_id = (f"{cell['context']}_s{cell['scale']:g}_{cell['name']}")
            result_path = results_dir / f"{cell_id}.json"
            log_path = logs_dir / f"{cell_id}.log"
            config = _policy_config(args, cell["name"], cell["actor_dir"],
                                    record_windows=(args.mode == "collect"))
            print(f"[{index}/{len(cells)}] {cell_id} scale={cell['scale']:g}",
                  flush=True)
            try:
                payload, elapsed, status = _run_cell(
                    args, cell, cell["trace_path"], cell["trace_sha"], config,
                    result_path, log_path)
            except subprocess.TimeoutExpired:
                payload, elapsed, status = None, args.timeout_s, "timeout"
            except (OSError, ValueError) as error:
                payload, elapsed, status = None, 0.0, str(error)
            service_scale = cell["mean_total"] / args.rate_tokens_s
            record = {
                "source": args.source,
                "context": cell["context"], "scale": cell["scale"],
                "name": cell["name"], "requests": cell["requests"],
                "mean_total_tokens": cell["mean_total"],
                "service_scale_s": service_scale,
                "execution_mode": args.execution_mode,
                "max_requests": args.max_requests,
                "rate_tokens_s": args.rate_tokens_s,
                "window_sec": args.window_sec,
                "status": status, "elapsed_s": elapsed,
                "result_json": str(result_path),
            }
            if payload is not None:
                reward, components, metrics = reward_from_payload(
                    payload, requests=cell["requests"],
                    k=args.max_requests, rate=args.rate_tokens_s,
                    service_scale_s=service_scale)
                policy_stats = ((payload.get("scheduler_runtime") or {})
                                .get("main", {}).get("scheduling_policy")
                                or {})
                record.update({
                    "reward": reward, "reward_components": components,
                    "metrics": metrics,
                    "knobs": {
                        "gamma": policy_stats.get("gamma"),
                        "cap": policy_stats.get("cap"),
                        "tau": policy_stats.get("tau"),
                        "preempt": policy_stats.get("preempt"),
                        "t_est_s": policy_stats.get("t_est_s"),
                    },
                    "windows_finalized": policy_stats.get("windows_finalized"),
                    "window_records": policy_stats.get("window_records"),
                })
                summary_rows.append({
                    "context": cell["context"], "scale": cell["scale"],
                    "name": cell["name"], "status": status,
                    "reward": round(reward, 6),
                    "e2e_mean_s": metrics.get("e2e_mean_s"),
                    "e2e_p99_s": metrics.get("e2e_p99_s"),
                    "ttft_mean_s": metrics.get("ttft_mean_s"),
                    "preemptions": metrics.get("preemptions"),
                    "completed": metrics.get("completed_requests"),
                    "utilization": metrics.get("utilization"),
                    "elapsed_s": elapsed,
                })
            else:
                record["error"] = status
                summary_rows.append({
                    "context": cell["context"], "scale": cell["scale"],
                    "name": cell["name"], "status": status,
                    "elapsed_s": elapsed,
                })
            jsonl.write(json.dumps(record) + "\n")
            jsonl.flush()

    columns = ("context", "scale", "name", "status", "reward", "e2e_mean_s",
               "e2e_p99_s", "ttft_mean_s", "preemptions", "completed",
               "utilization", "elapsed_s")
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)
    ok = sum(1 for row in summary_rows if row["status"] in ("ok", "cached"))
    by_name = {}
    for row in summary_rows:
        if row["status"] not in ("ok", "cached"):
            continue
        by_name.setdefault(row["name"], []).append(float(row["reward"]))
    for name, rewards in sorted(by_name.items()):
        mean = sum(rewards) / len(rewards)
        print(f"  {name}: n={len(rewards)} mean_reward={mean:.4f}")
    print(f"done: {ok}/{len(summary_rows)} ok; {jsonl_path}")
    return 0 if ok == len(summary_rows) else 1


if __name__ == "__main__":
    sys.exit(main())
