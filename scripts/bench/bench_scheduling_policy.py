#!/usr/bin/env python3
"""Run the scheduling-policy grid on the uni3sim vLLM CPU simulator.

Cells = (trace block, target utilization rho, policy).  Each cell invokes
``scripts/run_serving_simulation.py`` as a subprocess with the production
trace reader, one ``--trace-arrival-rate-scale`` chosen so the offered load
matches ``rho`` under ``rho = lambda * E[total_tokens] / rate_tokens_s``,
and the policy's ``--scheduling-policy-config`` JSON.  Results come back from
the per-cell output JSON:

  * ``metrics.latency_distributions`` (seconds): mean from the empirical CDF,
    P50/P99 from the P0-P100 quantile points;
  * ``scheduler_runtime.main.scheduling_policy``: controller stats, including
    preemption count and the last decoded actor knobs;
  * ``scheduler_progress.summary``: token-conservation aggregates.

Inputs come from ``scripts/bench/prepare_policy_trace.py`` (trace CSVs +
predictor JSONs + manifest.json).  Outputs (``--out-dir``): ``results/*.json``
raw payloads, ``logs/*.log`` subprocess logs, ``summary.csv`` per cell and
``summary_by_policy.csv`` source x rho x policy means.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

POLICIES = ("fcfs", "sjf", "srpt", "v10", "uniboost")
_SUMMARY_COLUMNS = (
    "source", "block_index", "rho_target", "policy", "status",
    "requests", "span_s", "mean_total_tokens", "arrival_scale",
    "e2e_mean_s", "e2e_p50_s", "e2e_p99_s",
    "ttft_mean_s", "ttft_p50_s", "ttft_p99_s",
    "tpot_mean_s", "tpot_p99_s",
    "request_throughput_per_s", "output_token_throughput_per_s",
    "preemptions", "quota_used", "windows_finalized",
    "actor_preempt", "gamma", "cap", "tau",
    "completed_requests", "scheduled_tokens", "prefill_tokens",
    "decode_tokens", "end_time_s",
    "elapsed_s", "result_json", "log", "error",
)


def _distribution_stats(distribution: object) -> dict:
    if not isinstance(distribution, dict):
        return {}
    if distribution.get("availability") != "available":
        return {}
    quantiles = distribution["quantiles"]
    percentiles = quantiles["percentiles"]
    values = quantiles["values_s"]
    by_percentile = dict(zip(percentiles, values))
    cdf_values = distribution["empirical_cdf"]["values_s"]
    probabilities = distribution["empirical_cdf"]["cumulative_probabilities"]
    mean = 0.0
    prior = 0.0
    for value, probability in zip(cdf_values, probabilities):
        mean += value * (probability - prior)
        prior = probability
    return {
        "mean_s": mean,
        "p50_s": by_percentile.get(50),
        "p99_s": by_percentile.get(99),
    }


def _as_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _summarize(payload: dict) -> dict:
    metrics = payload.get("metrics") or {}
    distributions = metrics.get("latency_distributions") or {}
    row: dict = {}
    for prefix, field in (("e2e", "latency_s"), ("ttft", "ttft_s"),
                          ("tpot", "tpot_s")):
        stats = _distribution_stats(distributions.get(field))
        for stat, value in stats.items():
            row[f"{prefix}_{stat}"] = value
    for field in ("request_throughput_per_s",
                  "output_token_throughput_per_s"):
        row[field] = _as_number(metrics.get(field))
    policy_stats = (
        (payload.get("scheduler_runtime") or {})
        .get("main", {})
        .get("scheduling_policy") or {})
    row["preemptions"] = _as_number(policy_stats.get("preemptions"))
    row["quota_used"] = _as_number(policy_stats.get("quota_used"))
    row["windows_finalized"] = _as_number(
        policy_stats.get("windows_finalized"))
    row["actor_preempt"] = policy_stats.get("preempt")
    for name in ("gamma", "cap", "tau"):
        row[name] = _as_number(policy_stats.get(name))
    summary = ((payload.get("scheduler_progress") or {}).get("summary") or {})
    for name in ("completed_requests", "scheduled_tokens",
                 "prefill_tokens", "decode_tokens", "end_time_s"):
        row[name] = _as_number(summary.get(name))
    return row


def _load_trace_manifest(traces_dir: Path) -> dict:
    path = traces_dir / "manifest.json"
    if not path.is_file():
        raise SystemExit(
            f"missing {path}; run scripts/bench/prepare_policy_trace.py first")
    return json.loads(path.read_text())


def _select_blocks(manifest: dict, sources: set[str] | None,
                   block_indices: set[int] | None, smoke: bool) -> list[dict]:
    blocks = [
        block for block in manifest["blocks"]
        if (sources is None or block["source"] in sources)
        and (block_indices is None or block["block_index"] in block_indices)
    ]
    if smoke:
        seen: set[str] = set()
        smoke_blocks = []
        for block in blocks:
            if block["source"] in seen:
                continue
            seen.add(block["source"])
            smoke_blocks.append(block)
        blocks = smoke_blocks
    if not blocks:
        raise SystemExit("no trace blocks selected")
    return blocks


def _policy_config(policy: str, block: dict, args) -> dict | None:
    if policy == "fcfs":
        return None
    config = {
        "rate_tokens_s": args.rate_tokens_s,
        "window_sec": args.window_sec,
    }
    if policy in ("sjf", "srpt", "v10"):
        config["predictor_json"] = str(
            Path(args.traces_dir) / block["predictor_json"])
    if policy == "v10":
        config.update({
            "actor_npz": args.actor_npz,
            "actor_sidecar": args.actor_sidecar,
            "hint": args.hint,
        })
    if policy == "uniboost":
        config.update({
            "preempt": True,
            "use_memguard": True,
            "memguard_bin": 256.0,
            "hysteresis": 0.1,
            "boost_scale": 1.0,
            "max_boost": 1e9,
            "gamma_initial": 0.1,
        })
    return config


def _arrival_scale(block: dict, rho: float, rate_tokens_s: float) -> float:
    mean_tokens = float(block["mean_total_tokens"])
    base_lambda = float(block["lambda_rps"])
    if mean_tokens <= 0.0 or base_lambda <= 0.0:
        raise SystemExit(
            f"{block['source']} block {block['block_index']}: "
            "non-positive base load")
    target_lambda = rho * rate_tokens_s / mean_tokens
    return target_lambda / base_lambda


def _runner_argv(args, block: dict, rho: float, policy: str,
                 result_path: Path) -> list[str]:
    reader = {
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
        "--trace-success-provenance": (
            "prepare_policy_trace.py emits success=1 on every row"),
    }
    argv = [
        sys.executable,
        str(Path(args.repo_root) / "scripts" / "run_serving_simulation.py"),
        "--production-trace", str(Path(args.traces_dir) / block["trace_csv"]),
        "--trace-source-sha256", block["trace_csv_sha256"],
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
        "--trace-arrival-rate-scale", f"{_arrival_scale(block, rho, args.rate_tokens_s):.6f}",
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
    ]
    for flag, value in reader.items():
        argv.extend((flag, value))
    if policy != "fcfs":
        config = _policy_config(policy, block, args)
        argv.extend((
            "--scheduling-policy", policy,
            "--scheduling-policy-config",
            json.dumps(config, sort_keys=True),
        ))
    return argv


def _cell_id(block: dict, rho: float, policy: str) -> str:
    return (f"{block['source']}_b{block['block_index']}"
            f"_rho{rho:g}_{policy}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_SUMMARY_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _policy_aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (row["source"], row["rho_target"], row["policy"])
        groups.setdefault(key, []).append(row)
    aggregated = []
    fields = ("e2e_mean_s", "e2e_p99_s", "ttft_mean_s", "tpot_mean_s",
              "preemptions", "request_throughput_per_s")
    for (source, rho, policy), members in sorted(groups.items()):
        row = {"source": source, "rho_target": rho, "policy": policy,
               "cells": len(members)}
        for field in fields:
            values = [m.get(field) for m in members
                      if isinstance(m.get(field), (int, float))]
            row[field] = sum(values) / len(values) if values else None
        aggregated.append(row)
    return aggregated


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces-dir",
        default=str(repo_root / "experiment_logs/serving/policy_bench/traces"))
    parser.add_argument(
        "--out-dir",
        default=str(repo_root / "experiment_logs/serving/policy_bench"))
    parser.add_argument("--sources", default=None,
                        help="comma-separated subset of trace sources")
    parser.add_argument("--block-indices", default=None,
                        help="comma-separated block indexes (default all)")
    parser.add_argument("--loads", default="0.5,0.9,1.5,2.0",
                        help="target utilization rho values")
    parser.add_argument("--policies", default=",".join(POLICIES))
    parser.add_argument("--rate-tokens-s", type=float, default=250.0,
                        help="service token rate used for rho and the policy")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--hint", type=float, default=1.0)
    parser.add_argument(
        "--actor-npz",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np/actor.npz")
    parser.add_argument(
        "--actor-sidecar",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np/"
                "actor_sidecar.json")
    parser.add_argument("--model",
                        default=str(repo_root / "configs/model/qwen3-4b.json"))
    parser.add_argument(
        "--hardware-config",
        default=str(repo_root / "configs/hardware/nvidia_a800.yaml"))
    parser.add_argument(
        "--memory-policy",
        default=str(repo_root
                    / "configs/runtime_memory_policy/nvidia_a800/qwen3-4b.json"))
    parser.add_argument("--prediction-method", default="roofline",
                        choices=("roofline", "midlayer", "pipeweave",
                                 "roofline_span_floor"))
    parser.add_argument("--execution-mode", default="accelerated",
                        choices=("accelerated", "reference", "fast"))
    parser.add_argument("--max-requests", type=int, default=256)
    parser.add_argument("--max-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--timeout-s", type=float, default=3600.0)
    parser.add_argument("--smoke", action="store_true",
                        help="one block per source; keeps --loads")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many cells (debug)")
    parser.add_argument("--force", action="store_true",
                        help="rerun cells whose result JSON already exists")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repo-root", default=str(repo_root),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    sources = (set(part.strip() for part in args.sources.split(","))
               if args.sources else None)
    block_indices = (set(int(part) for part in args.block_indices.split(","))
                     if args.block_indices else None)
    loads = [float(part) for part in args.loads.split(",")]
    policies = [part.strip() for part in args.policies.split(",")]
    unknown = [policy for policy in policies if policy not in POLICIES]
    if unknown:
        raise SystemExit(f"unknown policies: {unknown}")

    manifest = _load_trace_manifest(Path(args.traces_dir))
    blocks = _select_blocks(manifest, sources, block_indices, args.smoke)
    out_dir = Path(args.out_dir)
    results_dir = out_dir / "results"
    logs_dir = out_dir / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    cells = [(block, rho, policy)
             for block in blocks for rho in loads for policy in policies]
    if args.limit:
        cells = cells[:args.limit]
    print(f"{len(cells)} cells: {len(blocks)} blocks x {len(loads)} loads "
          f"x {len(policies)} policies")

    rows: list[dict] = []
    for cell_index, (block, rho, policy) in enumerate(cells, start=1):
        cell = _cell_id(block, rho, policy)
        result_path = results_dir / f"{cell}.json"
        log_path = logs_dir / f"{cell}.log"
        row = {
            "source": block["source"],
            "block_index": block["block_index"],
            "rho_target": rho,
            "policy": policy,
            "requests": block["request_count"],
            "span_s": block["block_span_s"],
            "mean_total_tokens": block["mean_total_tokens"],
            "arrival_scale": _arrival_scale(
                block, rho, args.rate_tokens_s),
            "result_json": str(result_path),
            "log": str(log_path),
        }
        if args.dry_run:
            print(" ".join(_runner_argv(
                args, block, rho, policy, result_path)))
            row["status"] = "dry_run"
            rows.append(row)
            continue
        if result_path.is_file() and not args.force:
            try:
                payload = json.loads(result_path.read_text())
            except (OSError, ValueError) as error:
                row["status"] = "error"
                row["error"] = f"unreadable cached result: {error}"
                rows.append(row)
                continue
            row["status"] = "ok"
            row.update(_summarize(payload))
            rows.append(row)
            print(f"[{cell_index}/{len(cells)}] {cell} cached")
            continue
        argv = _runner_argv(args, block, rho, policy, result_path)
        started = time.time()
        print(f"[{cell_index}/{len(cells)}] {cell} "
              f"scale={row['arrival_scale']:.3f}", flush=True)
        try:
            with log_path.open("w", encoding="utf-8") as log:
                log.write(" ".join(argv) + "\n\n")
                log.flush()
                completed = subprocess.run(
                    argv, cwd=args.repo_root, stdout=log,
                    stderr=subprocess.STDOUT, timeout=args.timeout_s)
            row["elapsed_s"] = round(time.time() - started, 1)
            if completed.returncode != 0:
                row["status"] = "error"
                row["error"] = f"exit code {completed.returncode}; see log"
                rows.append(row)
                continue
            payload = json.loads(result_path.read_text())
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
            row["elapsed_s"] = round(time.time() - started, 1)
            row["error"] = f"exceeded {args.timeout_s:g}s"
            rows.append(row)
            continue
        except (OSError, ValueError) as error:
            row["status"] = "error"
            row["elapsed_s"] = round(time.time() - started, 1)
            row["error"] = str(error)
            rows.append(row)
            continue
        row["status"] = "ok"
        row.update(_summarize(payload))
        rows.append(row)

    if not args.dry_run:
        _write_csv(out_dir / "summary.csv", rows)
        _write_csv(out_dir / "summary_by_policy.csv", _policy_aggregate(rows))
        ok = sum(1 for row in rows if row.get("status") == "ok")
        print(f"done: {ok}/{len(rows)} ok; summary: {out_dir / 'summary.csv'}")
    return 0 if all(row.get("status") in ("ok", "dry_run") for row in rows) \
        else 1


if __name__ == "__main__":
    sys.exit(main())
