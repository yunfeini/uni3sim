#!/usr/bin/env python3
"""Run full-trace (no sampling windows) policy comparisons on the test sets.

Each dataset is replayed as one complete trace (all rows, contexts=1) at the
protocol arrival rates.  The default comparison grid is:

  2 scenarios (colocated, pd_disagg)
  x 3 datasets (burstgpt3_full, burstgpt2_full, azure_full)
  x 4 load levels (low, medium, high, overload)
  x policies (default: fcfs, sjf, srpt, uniboost, v19)

Policies are the fixed-knob baselines plus the learned actor bundle:

  fcfs, sjf, srpt, uniboost, uniboost_nomg (DBS use_memguard=False ablation),
  v19

SJF/SRPT/v10 use a strictly causal online 32-bin E[response|input] predictor
updated only from completed requests; no evaluation-trace labels are used to
fit the predictor.

Every cell writes its own result JSON and log, and can be resumed (valid cached
results are reused unless --force is given).  `--estimate` prints the
calibrated runtime estimate without running any simulation.  Multi-scenario
runs write each scenario under `<out-dir>/<scenario>/`; the final comparison
output is standardized to mean/p99 E2E, TTFT and TPOT tables printed to stdout
and saved as `<out-dir>/comparison_metrics.csv` and
`<out-dir>/comparison_tables.md`.  `--phase-metrics` aggregates the per-phase
prefill/decode metrics across all selected scenarios after the grid finishes.

Runtime model (calibrated on the 99 short slice cells):
  steps ~= 0.285 * output_tokens_total  (range 0.26..0.30)
  wall_s ~= 30 + 0.048 * steps
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import heapq
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from collect_policy_episodes import (  # noqa: E402
    ARCHETYPES,
    aggregate_policy_stats,
    policy_stats_by_pool,
    reward_from_payload,
)
from collect_phase_metrics import collect as collect_phase_tables  # noqa: E402

SCENARIOS = ("colocated", "prefill", "decode", "pd_disagg")
DEFAULT_SCENARIOS = ("colocated", "pd_disagg")
SCENARIO_OUTPUT_NAMES = {
    "colocated": "full_traces",
    "prefill": "scenario_prefill",
    "decode": "scenario_decode",
    "pd_disagg": "scenario_pd_disagg",
}

DATASETS = {
    "burstgpt3_full": {
        "source": "burstgpt3", "block_index": 0, "scales": (8.0, 32.0)},
    "burstgpt2_full": {
        "source": "burstgpt2", "block_index": 0, "scales": (16.0, 64.0)},
    "azure_full": {
        "source": "azure", "block_index": 0, "scales": (0.1, 1.0)},
    "burstgpt3_b10610": {
        "source": "burstgpt3", "block_index": 10610, "scales": (8.0, 32.0)},
    "burstgpt2_b2880": {
        "source": "burstgpt2", "block_index": 2880, "scales": (16.0, 64.0)},
    "azure_b336": {
        "source": "azure", "block_index": 336, "scales": (0.1, 1.0)},
}

LOAD_LEVELS = ("low", "medium", "high", "overload")
LOAD_SCALES = {
    "burstgpt3_full": {
        "low": 8.0, "medium": 16.0, "high": 32.0, "overload": 64.0},
    "burstgpt2_full": {
        "low": 16.0, "medium": 32.0, "high": 64.0, "overload": 128.0},
    "azure_full": {
        "low": 0.1, "medium": 0.5, "high": 1.0, "overload": 2.0},
    "burstgpt3_b10610": {
        "low": 8.0, "medium": 16.0, "high": 32.0, "overload": 64.0},
    "burstgpt2_b2880": {
        "low": 16.0, "medium": 32.0, "high": 64.0, "overload": 128.0},
    "azure_b336": {
        "low": 0.1, "medium": 0.5, "high": 1.0, "overload": 2.0},
}
DEFAULT_POLICIES = ("fcfs", "sjf", "srpt", "uniboost", "v19")
DEFAULT_ACTORS = (
    "v19=/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np")
DEFAULT_WORKERS = 14

EST_STEPS_PER_OUTPUT = 0.285
EST_STEPS_PER_OUTPUT_LOW = 0.26
EST_STEPS_PER_OUTPUT_HIGH = 0.30
EST_BASE_S = 30.0
EST_SECONDS_PER_STEP = 0.048

LATENCY_COMPARISON_COLUMNS = (
    "scenario", "dataset", "load", "scale", "policy", "status",
    "e2e_mean_s", "e2e_p99_s", "ttft_mean_s", "ttft_p99_s",
    "tpot_mean_s", "tpot_p99_s",
)
LATENCY_COMPARISON_METRICS = (
    "e2e_mean_s", "e2e_p99_s", "ttft_mean_s", "ttft_p99_s",
    "tpot_mean_s", "tpot_p99_s",
)
LATENCY_TABLE_HEADER = (
    "load", "scale", "policy",
    "E2E mean (s)", "E2E p99 (s)", "TTFT mean (s)", "TTFT p99 (s)",
    "TPOT mean (ms)", "TPOT p99 (ms)",
)
LATENCY_TABLE_ALIGN = (
    "---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:",
)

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
    "--trace-success-provenance": "run_full_dataset_compare.py emits success=1",
}


def _parse_csv_list(text):
    return [part.strip() for part in (text or "").split(",") if part.strip()]


def _parse_actor_specs(text):
    actors = {}
    for part in _parse_csv_list(text):
        name, _, directory = part.partition("=")
        if not directory:
            raise SystemExit(f"--actors expects name=dir, got {part!r}")
        actors[name.strip()] = Path(directory.strip()).resolve()
    return actors


def _resolve_scenarios(args):
    raw = getattr(args, "scenarios", "") or ""
    if raw.strip():
        scenarios = _parse_csv_list(raw)
    elif getattr(args, "scenario", None):
        scenarios = [args.scenario]
    else:
        scenarios = list(DEFAULT_SCENARIOS)
    ordered = []
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise SystemExit(
                f"unknown scenario {scenario!r}; known={list(SCENARIOS)}")
        if scenario not in ordered:
            ordered.append(scenario)
    return ordered


def _resolve_load_levels(args):
    raw = getattr(args, "load_levels", "") or ""
    if raw.strip():
        labels = _parse_csv_list(raw)
    else:
        tier = getattr(args, "scale_tier", None) or "all"
        labels = list(LOAD_LEVELS) if tier == "all" else [tier]
    ordered = []
    for label in labels:
        if label not in LOAD_LEVELS:
            raise SystemExit(
                f"unknown load level {label!r}; known={list(LOAD_LEVELS)}")
        if label not in ordered:
            ordered.append(label)
    return ordered or list(LOAD_LEVELS)


def _resolve_scenario_out_dirs(args, scenarios, repo_root):
    base_dir = (repo_root / "experiment_logs/serving/policy_bench")
    out_arg = getattr(args, "out_dir", None)
    if len(scenarios) == 1:
        scenario = scenarios[0]
        out_dir = (Path(out_arg) if out_arg is not None
                   else base_dir / SCENARIO_OUTPUT_NAMES[scenario])
        return {scenario: out_dir.resolve()}
    root = Path(out_arg) if out_arg is not None else base_dir / \
        "two_scenario_four_load"
    root = root.resolve()
    return {scenario: root / scenario for scenario in scenarios}


def _scenario_tokens(scenario, input_tokens, output_tokens):
    if scenario == "colocated":
        return input_tokens, output_tokens
    if scenario == "prefill":
        # Prefill-only workload: keep prompt lengths and arrivals, emit one
        # terminal token so TTFT/latency metrics stay available.
        return input_tokens, 1
    if scenario == "decode":
        # Decode-dominated workload: keep output lengths and arrivals, shrink
        # the prompt to a single token so decode service dominates.
        return 1, output_tokens
    if scenario == "pd_disagg":
        return input_tokens, output_tokens
    raise SystemExit(f"unknown scenario {scenario!r}")


def _load_full_trace(path, output_cap, max_model_len, scenario="colocated",
                     sample_rows=0):
    """Read every row of a prepared trace and apply the episode protocol."""
    if scenario not in SCENARIOS:
        raise SystemExit(f"unknown scenario {scenario!r}")
    with path.open(newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    if not raw_rows:
        raise SystemExit(f"{path} has no rows")
    raw_rows.sort(key=lambda row: float(row["arrival_s"]))
    source_requests = len(raw_rows)
    if sample_rows and sample_rows < source_requests:
        if sample_rows < 1:
            raise SystemExit("--sample-rows must be >= 1")
        if sample_rows == 1:
            indices = (0,)
        else:
            indices = tuple(
                int(round(index * (source_requests - 1)
                          / (sample_rows - 1)))
                for index in range(sample_rows))
            if len(set(indices)) != sample_rows:
                raise SystemExit("sample_rows does not produce unique rows")
        raw_rows = [raw_rows[index] for index in indices]
    base_arrival = float(raw_rows[0]["arrival_s"])
    rows = []
    input_total = 0
    output_total = 0
    adjusted_requests = 0
    adjusted_tokens = 0
    max_input = 0
    max_output = 0
    max_inout = 0
    for row_index, row in enumerate(raw_rows):
        arrival = float(row["arrival_s"]) - base_arrival
        source_input = int(float(row["input_tokens"]))
        source_output = int(float(row["output_tokens"]))
        input_tokens, scenario_output = _scenario_tokens(
            scenario, source_input, source_output)
        if input_tokens <= 0 or input_tokens >= max_model_len:
            raise SystemExit(
                f"{path} row {row_index}: input_tokens={input_tokens} is not "
                f"in (0, {max_model_len})")
        output_tokens = min(
            scenario_output, output_cap, max_model_len - input_tokens)
        if output_tokens <= 0:
            raise SystemExit(
                f"{path} row {row_index}: no output capacity "
                f"(input={input_tokens}, max_model_len={max_model_len})")
        if output_tokens != scenario_output:
            adjusted_requests += 1
            adjusted_tokens += scenario_output - output_tokens
        rows.append({
            "arrival_s": arrival,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "adjusted_tokens": scenario_output - output_tokens,
            "prefix_hit_tokens": 0,
            "request_id": f"{path.stem}:c00:{row_index:04d}",
            "success": 1,
        })
        input_total += input_tokens
        output_total += output_tokens
        max_input = max(max_input, input_tokens)
        max_output = max(max_output, output_tokens)
        max_inout = max(max_inout, input_tokens + output_tokens)
    meta = {
        "scenario": scenario,
        "requests": len(rows),
        "source_requests": source_requests,
        "sampled_requests": len(rows),
        "sample_load_factor": source_requests / len(rows),
        "input_tokens_total": input_total,
        "output_tokens_total": output_total,
        "mean_total_tokens": (input_total + output_total) / len(rows),
        "span_s": rows[-1]["arrival_s"],
        "max_input_tokens": max_input,
        "max_output_tokens": max_output,
        "max_input_plus_output": max_inout,
        "adjusted_requests": adjusted_requests,
        "adjusted_tokens": adjusted_tokens,
    }
    return rows, meta


def _write_trace(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arrival_s", "input_tokens", "output_tokens",
                         "prefix_hit_tokens", "request_id", "success"])
        for row in rows:
            writer.writerow([f"{row['arrival_s']:.6f}", row["input_tokens"],
                             row["output_tokens"], 0, row["request_id"], 1])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _policy_spec(name, actor_dirs):
    if name in ARCHETYPES:
        return {
            "name": name,
            "archetype": name,
            "actor_dir": None,
            "policy": ARCHETYPES[name].get("policy", "v10"),
        }
    if name in actor_dirs:
        return {
            "name": name,
            "archetype": None,
            "actor_dir": actor_dirs[name],
            "policy": "v10",
        }
    raise SystemExit(
        f"unknown policy {name!r}; archetypes={sorted(ARCHETYPES)}, "
        f"actors={sorted(actor_dirs)}")


def _add_online_predictor(config, args):
    config["predictor_mode"] = "online_causal"
    config["predictor_max_model_len"] = args.max_model_len
    return config


def _policy_config_and_policy(args, spec):
    base = {
        "rate_tokens_s": args.rate_tokens_s,
        "window_sec": args.window_sec,
    }
    if spec.get("audit_pd_paths"):
        base["audit_pd_paths"] = True
    if spec.get("freeze_uniboost"):
        if spec.get("archetype") != "uniboost":
            raise ValueError("expected uniboost for gamma freeze")
        base["gamma_beta"] = 0.0
    if "phase_gate" in spec:
        base["phase_gate"] = spec["phase_gate"]
        _add_online_predictor(base, args)
        return base, "v10"
    if spec["actor_dir"] is not None:
        actor_dir = Path(spec["actor_dir"])
        base["actor_npz"] = str(actor_dir / "actor.npz")
        base["actor_sidecar"] = str(actor_dir / "actor_sidecar.json")
        _add_online_predictor(base, args)
        if "expert_gate" in spec:
            base["expert_gate"] = spec["expert_gate"]
        return base, "v10"
    if args.actor_npz and args.actor_sidecar:
        base["actor_npz"] = args.actor_npz
        base["actor_sidecar"] = args.actor_sidecar
    config = dict(base)
    config.update(ARCHETYPES[spec["archetype"]])
    policy = config.pop("policy", "v10")
    if policy == "fcfs":
        # The fcfs scheduler rejects any --scheduling-policy-config (even {}).
        return None, policy
    if policy in ("sjf", "srpt", "v10"):
        _add_online_predictor(config, args)
    config["record_windows"] = True
    return config, policy


def _scenario_of(args):
    return getattr(args, "scenario", "colocated")


def _derive_pd_memory_policy(source_path, out_dir):
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from evaluation.serving.metrics.pd_disaggregation_study import (
        derive_runtime_memory_policy,
    )
    destination = Path(out_dir) / "configs" / "runtime_memory_policy_pd.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    derivation = derive_runtime_memory_policy(
        Path(source_path).resolve(), destination,
        deployment="pd_disagg",
        pool_roles=(("prefill-0", "prefill"), ("decode-0", "decode")))
    return destination, derivation


def _runner_argv(args, trace_path, trace_sha, scale, policy, config,
                 result_path):
    scenario = _scenario_of(args)
    deployment = "pd_disagg" if scenario == "pd_disagg" else "colocated"
    argv = [
        args.python,
        str(Path(args.repo_root) / "scripts" / "run_serving_simulation.py"),
        "--production-trace", str(trace_path),
        "--trace-source-sha256", trace_sha,
        "--model", args.model,
        "--hardware-config", args.hardware_config,
        "--deployment", deployment,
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
    if deployment == "pd_disagg":
        argv.extend((
            "--decode-hardware-config", args.hardware_config,
            "--decode-tp-size", "1",
            "--num-prefill-instances", "1",
            "--num-decode-instances", "1",
            "--transfer-algorithm", "send_recv",
            "--transfer-link", "nvlink",
        ))
    if getattr(args, "audit_pd_paths", False):
        argv.append("--audit-pd-paths")
    if getattr(args, "period_summary", None):
        argv.extend(("--period-summary", json.dumps(args.period_summary, sort_keys=True)))
    if config is not None:
        argv.extend(("--scheduling-policy-config",
                     json.dumps(config, sort_keys=True)))
    for flag, value in _READER.items():
        argv.extend((flag, value))
    return argv


def _load_payload(path):
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if "metrics" not in payload or "num_steps" not in payload:
        return None
    return payload


def _policy_stats_summary(payload):
    stats = aggregate_policy_stats(payload)
    return {
        "gamma": stats.get("gamma"),
        "cap": stats.get("cap"),
        "tau": stats.get("tau"),
        "preempt": stats.get("preempt"),
        "t_est_s": stats.get("t_est_s"),
    }


def _compact_pool_stats(payload):
    compact = {}
    for pool_name, stats in policy_stats_by_pool(payload).items():
        compact[pool_name] = {
            "policy": stats.get("policy"),
            "gamma": stats.get("gamma"),
            "cap": stats.get("cap"),
            "tau": stats.get("tau"),
            "preempt": stats.get("preempt"),
            "preemptions": stats.get("preemptions"),
            "windows_finalized": stats.get("windows_finalized"),
            "last_error": stats.get("last_error"),
        }
    return compact


def _make_record(args, dataset, cell, meta, payload, elapsed, status,
                 result_path, log_path, error=None):
    service_scale = meta["mean_total_tokens"] / args.rate_tokens_s
    record = {
        "scenario": cell.get("scenario", _scenario_of(args)),
        "dataset": dataset,
        "context": "c00",
        "load": cell.get("load"),
        "scale": cell["scale"],
        "arrival_rate_scale": float(cell["scale"]) * float(
            meta.get("sample_load_factor", 1.0)),
        "policy": cell["policy"],
        "requests": meta["requests"],
        "source_requests": meta.get("source_requests", meta["requests"]),
        "sample_load_factor": meta.get("sample_load_factor", 1.0),
        "input_tokens_total": meta["input_tokens_total"],
        "output_tokens_total": meta["output_tokens_total"],
        "mean_total_tokens": meta["mean_total_tokens"],
        "service_scale_s": service_scale,
        "adjusted_requests": meta["adjusted_requests"],
        "adjusted_tokens": meta["adjusted_tokens"],
        "status": status,
        "predictor_mode": "online_causal",
        "elapsed_s": elapsed,
        "result_json": str(result_path),
        "log": str(log_path),
    }
    if payload is not None:
        reward, components, metrics = reward_from_payload(
            payload, requests=meta["requests"], k=args.max_requests,
            rate=args.rate_tokens_s, service_scale_s=service_scale)
        costs = payload.get("report_output_costs") or {}
        policy_stats = aggregate_policy_stats(payload)
        pool_stats = _compact_pool_stats(payload)
        record.update({
            "reward": reward,
            "reward_components": components,
            "metrics": metrics,
            "num_steps": payload.get("num_steps"),
            "peak_rss_bytes": payload.get("process_peak_rss_bytes"),
            "simulation_wall_s": costs.get("simulation_wall_s"),
            "report_total_wall_s": costs.get("total_wall_s"),
            "knobs": _policy_stats_summary(payload),
            "predictor": policy_stats.get("predictor"),
            "pool_policy_stats": pool_stats,
        })
        if record["elapsed_s"] is None:
            total_wall = costs.get("total_wall_s")
            if isinstance(total_wall, (int, float)):
                record["elapsed_s"] = round(float(total_wall), 1)
    if error is not None:
        record["error"] = error
    return record


def _run_cell(args, dataset, cell, meta, trace_path, trace_sha):
    results_dir = Path(args.out_dir) / dataset / "results"
    logs_dir = Path(args.out_dir) / dataset / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    cell_id = f"{dataset}_s{cell['scale']:g}_{cell['policy']}"
    final_result = results_dir / f"{cell_id}.json"
    tmp_result = results_dir / f".{cell_id}.tmp.json"
    log_path = logs_dir / f"{cell_id}.log"
    config, policy = _policy_config_and_policy(args, cell["spec"])
    if not args.force and final_result.is_file():
        payload = _load_payload(final_result)
        if payload is not None:
            return _make_record(
                args, dataset, cell, meta, payload, None, "cached",
                final_result, log_path)
    load_factor = float(meta.get("sample_load_factor", 1.0))
    arrival_scale = cell["scale"] * load_factor
    argv = _runner_argv(args, trace_path, trace_sha, arrival_scale, policy,
                        config, tmp_result)
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    timeout = None if args.timeout_s <= 0 else args.timeout_s
    started = time.time()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            log.write(" ".join(argv) + "\n\n")
            log.flush()
            completed = subprocess.run(
                argv, cwd=args.repo_root, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return _make_record(
            args, dataset, cell, meta, None, round(time.time() - started, 1),
            "timeout", final_result, log_path,
            error=f"timeout after {timeout}s; see {log_path}")
    except OSError as error:
        return _make_record(
            args, dataset, cell, meta, None, 0.0, "error",
            final_result, log_path, error=str(error))
    elapsed = round(time.time() - started, 1)
    if completed.returncode != 0:
        error = f"exit code {completed.returncode}; see {log_path}"
        return _make_record(
            args, dataset, cell, meta, None, elapsed, "error",
            final_result, log_path, error=error)
    payload = _load_payload(tmp_result)
    if payload is None:
        error = f"missing or invalid result payload {tmp_result}"
        return _make_record(
            args, dataset, cell, meta, None, elapsed, "error",
            final_result, log_path, error=error)
    os.replace(tmp_result, final_result)
    tmp_costs = tmp_result.with_suffix(".costs.json")
    if tmp_costs.is_file():
        os.replace(tmp_costs, final_result.with_suffix(".costs.json"))
    return _make_record(
        args, dataset, cell, meta, payload, elapsed, "ok",
        final_result, log_path)


def _estimate_cell_seconds(meta, factor, base_s=None, per_step_s=None,
                           scenario=None):
    units = meta["output_tokens_total"]
    scenario = scenario or meta.get("scenario", "colocated")
    if scenario in ("prefill", "pd_disagg"):
        # At least one model step per request in addition to decode work.
        units = units + meta["requests"]
    steps = factor * units
    return (EST_BASE_S if base_s is None else base_s) + \
        (EST_SECONDS_PER_STEP if per_step_s is None else per_step_s) * steps


def _simulate_makespan(durations, workers):
    if not durations:
        return 0.0
    slots = min(workers, len(durations))
    heap = [0.0] * slots
    heapq.heapify(heap)
    for duration in durations:
        finish = heapq.heappop(heap) + duration
        heapq.heappush(heap, finish)
    return max(heap)


def _resolve_manifest_blocks(traces_dir):
    manifest = json.loads(
        (Path(traces_dir) / "manifest.json").read_text())
    blocks = {}
    for block in manifest["blocks"]:
        blocks[(block["source"], block["block_index"])] = block
    return blocks


def _cell_key(cell):
    return (cell["scenario"], cell["dataset"], cell["load"],
            cell["scale"], cell["policy"])


def _build_cells(args, actor_dirs, scenario=None):
    datasets = _parse_csv_list(args.datasets)
    if not datasets:
        datasets = list(DATASETS)
    for dataset in datasets:
        if dataset not in DATASETS:
            raise SystemExit(
                f"unknown dataset {dataset!r}; known={list(DATASETS)}")
    policies = _parse_csv_list(args.policies)
    if not policies:
        policies = list(DEFAULT_POLICIES)
    specs = {name: _policy_spec(name, actor_dirs) for name in policies}
    cells = []
    scenario = scenario or _scenario_of(args)
    load_levels = _resolve_load_levels(args)
    for dataset in datasets:
        scales = LOAD_SCALES[dataset]
        for load in load_levels:
            scale = scales[load]
            for policy in policies:
                cells.append({
                    "scenario": scenario,
                    "dataset": dataset,
                    "load": load,
                    "scale": scale,
                    "policy": policy,
                    "spec": specs[policy],
                })
    return datasets, policies, cells


def _dataset_metadata(args, dataset, blocks, write_traces):
    config = DATASETS[dataset]
    block = blocks.get((config["source"], config["block_index"]))
    if block is None:
        raise SystemExit(
            f"missing manifest block {config['source']}/{config['block_index']}")
    traces_dir = Path(args.traces_dir)
    block_csv = traces_dir / block["trace_csv"]
    rows, meta = _load_full_trace(
        block_csv, args.output_cap, args.max_model_len,
        scenario=_scenario_of(args),
        sample_rows=getattr(args, "sample_rows", 0))
    meta["block_csv"] = block_csv
    if not write_traces:
        return meta
    out_dir = Path(args.out_dir)
    trace_path = out_dir / "traces" / f"{dataset}_full.csv"
    meta["trace_path"] = trace_path
    meta["trace_sha"] = _write_trace(trace_path, rows)
    return meta


def _print_estimate(args, datasets, policies, scenario_contexts):
    scenarios = list(scenario_contexts)
    print(f"Scenarios: {', '.join(scenarios)}", flush=True)
    print("Runtime estimate (calibrated on 99 slice cells: "
          "steps ~= 0.285*output_tokens, wall_s ~= 30 + 0.048*steps; "
          "prefill/PD add one step per request and are rough estimates)",
          flush=True)
    print(f"{'dataset':18s} {'rows':>6s} {'in_tokens':>12s} "
          f"{'out_tokens':>12s} {'cells':>5s} {'steps/cell':>10s} "
          f"{'wall/cell':>10s} {'range':>14s} {'serial_h':>8s}", flush=True)
    all_central = []
    all_low = []
    all_high = []
    total_cells = 0
    loads_seen = []
    for context in scenario_contexts.values():
        for cell in context["cells"]:
            total_cells += 1
            if cell["load"] not in loads_seen:
                loads_seen.append(cell["load"])
    for dataset in datasets:
        meta_primary = next(iter(scenario_contexts.values()))["metas"][dataset]
        dataset_cells = []
        for context in scenario_contexts.values():
            dataset_cells.extend(
                cell for cell in context["cells"]
                if cell["dataset"] == dataset)
        n_cells = len(dataset_cells)
        steps_values = []
        centrals = []
        lows = []
        highs = []
        for cell in dataset_cells:
            meta = scenario_contexts[cell["scenario"]]["metas"][dataset]
            units = meta["output_tokens_total"]
            if cell["scenario"] in ("prefill", "pd_disagg"):
                units += meta["requests"]
            steps_values.append(EST_STEPS_PER_OUTPUT * units)
            centrals.append(_estimate_cell_seconds(
                meta, EST_STEPS_PER_OUTPUT, scenario=cell["scenario"]))
            lows.append(_estimate_cell_seconds(
                meta, EST_STEPS_PER_OUTPUT_LOW, scenario=cell["scenario"]))
            highs.append(_estimate_cell_seconds(
                meta, EST_STEPS_PER_OUTPUT_HIGH, scenario=cell["scenario"]))
        avg_steps = sum(steps_values) / n_cells
        avg_central = sum(centrals) / n_cells
        low = min(lows)
        high = max(highs)
        serial_h = sum(centrals) / 3600.0
        print(f"{dataset:18s} {meta_primary['requests']:6d} "
              f"{meta_primary['input_tokens_total']:12d} "
              f"{meta_primary['output_tokens_total']:12d} {n_cells:5d} "
              f"{avg_steps:10.0f} {avg_central / 60.0:8.1f} min "
              f"{low / 60.0:6.1f}-{high / 60.0:5.1f} min "
              f"{serial_h:8.2f}", flush=True)
        if meta_primary.get("source_requests",
                            meta_primary["requests"]) != meta_primary["requests"]:
            print(f"  note: evenly sampled {meta_primary['requests']}/"
                  f"{meta_primary['source_requests']} rows (first..last); "
                  f"arrival rate scale x{meta_primary['sample_load_factor']:g}",
                  flush=True)
        if meta_primary["adjusted_requests"]:
            print(f"  note: {meta_primary['adjusted_requests']} requests "
                  f"clamped to max_model_len={args.max_model_len} "
                  f"(-{meta_primary['adjusted_tokens']} output tokens)",
                  flush=True)
        all_central.extend(centrals)
        all_low.extend(lows)
        all_high.extend(highs)
    central = _simulate_makespan(all_central, args.workers)
    low = _simulate_makespan(all_low, args.workers)
    high = _simulate_makespan(all_high, args.workers)
    cpu_hours = sum(all_central) / 3600.0
    print(f"Grid: {total_cells} cells ({len(scenarios)} scenarios x "
          f"{len(datasets)} datasets x {len(loads_seen)} loads "
          f"({','.join(loads_seen)}) x policies {','.join(policies)})",
          flush=True)
    print(f"Parallel wall with {args.workers} workers: "
          f"~{central / 3600.0:.2f} h (range {low / 3600.0:.2f}-"
          f"{high / 3600.0:.2f} h); total CPU ~{cpu_hours:.1f} h",
          flush=True)


def _write_outputs(args, cells, metas, records_by_key):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "episodes.jsonl"
    summary_path = out_dir / "summary.csv"
    records = []
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for cell in cells:
            record = records_by_key.get(_cell_key(cell))
            if record is None:
                continue
            records.append(record)
            jsonl.write(json.dumps(record) + "\n")
    columns = (
        "scenario", "dataset", "context", "load", "scale", "policy", "status",
        "reward", "e2e_mean_s", "e2e_p50_s", "e2e_p99_s", "ttft_mean_s",
        "ttft_p99_s", "tpot_mean_s", "tpot_p99_s", "request_throughput_per_s",
        "preemptions", "completed", "requests", "utilization", "num_steps",
        "elapsed_s", "result_json",
    )
    summary_rows = []
    for record in records:
        metrics = record.get("metrics") or {}
        summary_rows.append({
            "scenario": record.get("scenario", "colocated"),
            "dataset": record["dataset"],
            "context": record["context"],
            "load": record.get("load"),
            "scale": record["scale"],
            "policy": record["policy"],
            "status": record["status"],
            "reward": (round(record["reward"], 6)
                       if isinstance(record.get("reward"), (int, float))
                       else None),
            "e2e_mean_s": metrics.get("e2e_mean_s"),
            "e2e_p50_s": metrics.get("e2e_p50_s"),
            "e2e_p99_s": metrics.get("e2e_p99_s"),
            "ttft_mean_s": metrics.get("ttft_mean_s"),
            "ttft_p99_s": metrics.get("ttft_p99_s"),
            "tpot_mean_s": metrics.get("tpot_mean_s"),
            "tpot_p99_s": metrics.get("tpot_p99_s"),
            "request_throughput_per_s": metrics.get("request_throughput_per_s"),
            "preemptions": metrics.get("preemptions"),
            "completed": metrics.get("completed_requests"),
            "requests": record.get("requests"),
            "utilization": metrics.get("utilization"),
            "num_steps": record.get("num_steps"),
            "elapsed_s": record.get("elapsed_s"),
            "result_json": record.get("result_json"),
        })
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)
    return records, jsonl_path, summary_path


def _report_number(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _build_latency_comparison_rows(summary_paths):
    rows = []
    for summary_path in summary_paths:
        with summary_path.open(newline="") as stream:
            for source in csv.DictReader(stream):
                row = {
                    key: source.get(key)
                    for key in ("scenario", "dataset", "load", "scale",
                                "policy", "status")
                }
                for metric in LATENCY_COMPARISON_METRICS:
                    row[metric] = _report_number(source.get(metric))
                rows.append(row)
    return rows


def _latency_comparison_groups(rows):
    groups = {}
    for row in rows:
        key = (row.get("scenario") or "", row.get("dataset") or "")
        groups.setdefault(key, []).append(row)
    return groups


def _format_scale(value):
    number = _report_number(value)
    if number is None:
        return "-" if value in (None, "") else str(value)
    return f"{number:g}"


def _format_latency_value(metric, value):
    number = _report_number(value)
    if number is None:
        return "-"
    if metric in ("tpot_mean_s", "tpot_p99_s"):
        return f"{number * 1000.0:.2f}"
    return f"{number:.4f}"


def _latency_comparison_markdown(rows):
    lines = [
        "# E2E / TTFT / TPOT comparison tables",
        "",
        "Units: E2E and TTFT in seconds (s); TPOT in milliseconds (ms). "
        "Unavailable cells are shown as `-` (see `comparison_metrics.csv` "
        "for status).",
        "",
    ]
    for (scenario, dataset), group in _latency_comparison_groups(
            rows).items():
        lines.append(f"## {scenario} / {dataset}")
        lines.append("")
        lines.append("| " + " | ".join(LATENCY_TABLE_HEADER) + " |")
        lines.append("| " + " | ".join(LATENCY_TABLE_ALIGN) + " |")
        for row in group:
            values = [
                str(row.get("load") or "-"),
                _format_scale(row.get("scale")),
                str(row.get("policy") or "-"),
            ]
            values.extend(
                _format_latency_value(metric, row.get(metric))
                for metric in LATENCY_COMPARISON_METRICS)
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")
    return "\n".join(lines)


def _print_latency_comparison(rows):
    for (scenario, dataset), group in _latency_comparison_groups(
            rows).items():
        print(f"=== {scenario} / {dataset}: mean/p99/ttft/tpot ===",
              flush=True)
        print("  " + f"{'load':<8s} {'scale':>6s} {'policy':<10s} "
              + " ".join(f"{header:>14s}"
                         for header in LATENCY_TABLE_HEADER[3:]),
              flush=True)
        for row in group:
            values = [
                f"{str(row.get('load') or '-'):<8s}",
                f"{_format_scale(row.get('scale')):>6s}",
                f"{str(row.get('policy') or '-'):<10s}",
            ]
            values.extend(
                f"{_format_latency_value(metric, row.get(metric)):>14s}"
                for metric in LATENCY_COMPARISON_METRICS)
            print("  " + " ".join(values), flush=True)


def _write_latency_report(report_dir, summary_paths):
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = _build_latency_comparison_rows(summary_paths)
    csv_path = report_dir / "comparison_metrics.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=LATENCY_COMPARISON_COLUMNS,
            extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    markdown_path = report_dir / "comparison_tables.md"
    markdown_path.write_text(
        _latency_comparison_markdown(rows) + "\n", encoding="utf-8")
    return rows, csv_path, markdown_path


def main(argv=None):
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces-dir",
        default=str(repo_root / "experiment_logs/serving/policy_bench/traces"))
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output root directory (default: single scenario uses its "
             "legacy directory; multi-scenario uses "
             "experiment_logs/serving/policy_bench/two_scenario_four_load "
             "with one <scenario>/ subdirectory per scenario)")
    parser.add_argument(
        "--scenarios", default="",
        help="comma list of scenarios (default: colocated,pd_disagg)")
    parser.add_argument(
        "--scenario", default=None, choices=SCENARIOS,
        help="legacy single-scenario shorthand; ignored when --scenarios is set")
    parser.add_argument("--datasets", default="",
                        help="comma list of dataset keys (default: all three)")
    parser.add_argument(
        "--load-levels", default="",
        help="comma list of load levels from low,medium,high,overload "
             "(default: all four)")
    parser.add_argument(
        "--scale-tier", default="all", choices=("all",) + LOAD_LEVELS,
        help="legacy single load-level alias; 'all' selects all four")
    parser.add_argument(
        "--sample-rows", type=int, default=0,
        help=("evenly sample N trace rows covering first/last; default 0 "
              "uses every row. Sampled arrivals are rate-compensated by "
              "source_rows/N to preserve the protocol offered load."))
    parser.add_argument("--policies", default="",
                        help="comma list of policies/actors "
                             f"(default: {','.join(DEFAULT_POLICIES)})")
    parser.add_argument("--actors", default=DEFAULT_ACTORS,
                        help="comma list name=dir with actor.npz sidecar")
    parser.add_argument(
        "--actor-npz",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np/actor.npz")
    parser.add_argument(
        "--actor-sidecar",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/np/"
                "actor_sidecar.json")
    parser.add_argument("--output-cap", type=int, default=4096)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--estimate", action="store_true",
                        help="print runtime estimate without running")
    parser.add_argument(
        "--phase-metrics", action="store_true",
        help="after the grid, aggregate prefill/decode phase CSVs across "
             "the selected scenario summaries")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--rate-tokens-s", type=float, default=250.0)
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--max-requests", type=int, default=4)
    parser.add_argument("--max-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--execution-mode", default="fast",
                        choices=("accelerated", "reference", "fast"))
    parser.add_argument("--prediction-method", default="roofline",
                        choices=("roofline", "midlayer", "pipeweave",
                                 "roofline_span_floor"))
    parser.add_argument(
        "--model",
        default=str(repo_root / "configs/model/qwen3-4b.json"))
    parser.add_argument(
        "--hardware-config",
        default=str(repo_root / "configs/hardware/nvidia_a800.yaml"))
    parser.add_argument(
        "--memory-policy",
        default=str(repo_root / "experiment_logs/serving/policy_bench/"
                    "configs/qwen3-4b-k4.json"))
    parser.add_argument("--timeout-s", type=float, default=0.0,
                        help="per-cell subprocess timeout; <=0 means none")
    venv_python = repo_root / ".venv-vllm011/bin/python"
    parser.add_argument("--python",
                        default=str(venv_python if venv_python.is_file()
                                    else Path(sys.executable)))
    parser.add_argument("--repo-root", default=str(repo_root),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    args.repo_root = str(Path(args.repo_root).resolve())
    args.model = str(Path(args.model).resolve())
    args.hardware_config = str(Path(args.hardware_config).resolve())
    args.memory_policy = str(Path(args.memory_policy).resolve())
    if args.out_dir is not None:
        args.out_dir = str(Path(args.out_dir).resolve())
    args.traces_dir = str(Path(args.traces_dir).resolve())

    scenarios = _resolve_scenarios(args)
    scenario_out_dirs = _resolve_scenario_out_dirs(
        args, scenarios, repo_root)
    actor_dirs = _parse_actor_specs(args.actors)
    contexts = {}
    for scenario in scenarios:
        scenario_args = argparse.Namespace(**vars(args))
        scenario_args.scenario = scenario
        scenario_args.out_dir = str(scenario_out_dirs[scenario])
        datasets, policies, cells = _build_cells(scenario_args, actor_dirs)
        contexts[scenario] = {
            "args": scenario_args,
            "datasets": datasets,
            "policies": policies,
            "cells": cells,
            "metas": {},
        }
    datasets = contexts[scenarios[0]]["datasets"]
    policies = contexts[scenarios[0]]["policies"]
    for policy in policies:
        spec = next(cell["spec"] for cell in contexts[scenarios[0]]["cells"]
                    if cell["policy"] == policy)
        if spec["actor_dir"] is not None:
            actor_dir = Path(spec["actor_dir"])
            for name in ("actor.npz", "actor_sidecar.json"):
                if not (actor_dir / name).is_file():
                    raise SystemExit(f"missing actor file {actor_dir / name}")
    blocks = _resolve_manifest_blocks(args.traces_dir)
    for context in contexts.values():
        scenario_args = context["args"]
        context["metas"] = {
            dataset: _dataset_metadata(
                scenario_args, dataset, blocks,
                write_traces=not args.estimate)
            for dataset in context["datasets"]
        }
    _print_estimate(args, datasets, policies, contexts)
    if args.estimate:
        return 0

    base_memory_policy = args.memory_policy
    for scenario, context in contexts.items():
        scenario_args = context["args"]
        if scenario == "pd_disagg":
            pd_memory_policy, derivation = _derive_pd_memory_policy(
                base_memory_policy, scenario_args.out_dir)
            scenario_args.memory_policy = str(pd_memory_policy)
            derivation_path = (Path(scenario_args.out_dir) / "configs" /
                               "runtime_memory_policy_pd_derivation.json")
            derivation_path.write_text(
                json.dumps(derivation, indent=2, sort_keys=True) + "\n")
            print(f"PD runtime memory policy: {scenario_args.memory_policy}",
                  flush=True)
    for scenario, context in contexts.items():
        print(f"Writing {scenario} outputs to "
              f"{context['args'].out_dir}", flush=True)

    indexed_cells = {}
    for context in contexts.values():
        for cell in context["cells"]:
            indexed_cells[_cell_key(cell)] = cell
    records_by_key = {}
    total = len(indexed_cells)
    done = 0

    def _ordered_records(cells):
        return {
            _cell_key(cell): records_by_key[_cell_key(cell)]
            for cell in cells if _cell_key(cell) in records_by_key
        }

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers) as pool:
        future_to_key = {}
        for scenario, context in contexts.items():
            scenario_args = context["args"]
            for cell in context["cells"]:
                dataset = cell["dataset"]
                meta = context["metas"][dataset]
                future = pool.submit(
                    _run_cell, scenario_args, dataset, cell, meta,
                    meta["trace_path"], meta["trace_sha"])
                future_to_key[future] = _cell_key(cell)
        for future in concurrent.futures.as_completed(future_to_key):
            key = future_to_key[future]
            cell = indexed_cells[key]
            scenario = cell["scenario"]
            context = contexts[scenario]
            scenario_args = context["args"]
            dataset = cell["dataset"]
            scale = cell["scale"]
            policy = cell["policy"]
            cell_id = f"{dataset}_s{scale:g}_{policy}"
            try:
                record = future.result()
            except Exception as error:  # keep other cells running
                meta = context["metas"][dataset]
                result_path = (Path(scenario_args.out_dir) / dataset /
                               "results" / f"{cell_id}.json")
                log_path = (Path(scenario_args.out_dir) / dataset / "logs" /
                            f"{cell_id}.log")
                record = _make_record(
                    scenario_args, dataset, cell, meta, None, None, "error",
                    result_path, log_path, error=repr(error))
            records_by_key[key] = record
            done += 1
            reward = record.get("reward")
            reward_text = (f" reward={reward:.4f}"
                           if isinstance(reward, (int, float)) else "")
            elapsed = record.get("elapsed_s")
            elapsed_text = (f" elapsed={elapsed:.1f}s"
                            if isinstance(elapsed, (int, float)) else "")
            print(f"[{done}/{total}] {scenario}/{cell_id} "
                  f"status={record['status']}{reward_text} "
                  f"steps={record.get('num_steps')}{elapsed_text}",
                  flush=True)
            _write_outputs(
                scenario_args, context["cells"], context["metas"],
                _ordered_records(context["cells"]))

    all_records = []
    summary_paths = []
    for scenario, context in contexts.items():
        records, jsonl_path, summary_path = _write_outputs(
            context["args"], context["cells"], context["metas"],
            _ordered_records(context["cells"]))
        context["records"] = records
        context["jsonl_path"] = jsonl_path
        context["summary_path"] = summary_path
        all_records.extend(records)
        summary_paths.append(summary_path)

    root_out = (Path(scenario_out_dirs[scenarios[0]])
                if len(scenarios) == 1
                else Path(scenario_out_dirs[scenarios[0]]).parent)
    report_rows, report_csv, report_md = _write_latency_report(
        root_out, summary_paths)
    _print_latency_comparison(report_rows)
    print(f"comparison tables: {report_csv}; {report_md}", flush=True)
    ok = sum(1 for record in all_records
             if record["status"] in ("ok", "cached"))
    summary_text = "; ".join(
        f"{scenario}:{context['summary_path']}"
        for scenario, context in contexts.items())
    print(f"done: {ok}/{total} ok; {summary_text}", flush=True)
    if args.phase_metrics:
        out_csv = root_out / "phase_metrics.csv"
        out_pool_csv = root_out / "phase_pool_metrics.csv"
        phase_rows, pool_rows = collect_phase_tables(
            summary_paths, out_csv, out_pool_csv)
        print(f"phase metrics: {len(phase_rows)} rows -> {out_csv}; "
              f"pool rows: {len(pool_rows)} -> {out_pool_csv}", flush=True)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
