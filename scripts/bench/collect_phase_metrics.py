#!/usr/bin/env python3
"""Extract prefill/decode phase metrics from policy-bench result payloads.

``scheduler_progress.series`` already separates every scheduler step into
``prefill_tokens`` and ``decode_tokens``.  In PD-disaggregated runs these
belong to independent ``prefill-*`` / ``decode-*`` pools; in colocated runs a
single ``main`` pool may mix both phases in one step, which is reported via
``mixed_steps`` / ``mixed_step_time_s`` instead of silently hiding the overlap.
``metrics.latency_distributions`` supplies the request-level prefill-to-first
token latency (TTFT) and decode inter-token latency (TPOT).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

PHASE_COLUMNS = [
    "scenario", "dataset", "context", "load", "scale", "policy", "status",
    "requests", "completed", "num_steps", "elapsed_s",
    "prefill_tokens", "prefill_token_share", "prefill_steps",
    "prefill_request_rows", "prefill_active_s", "prefill_span_s",
    "prefill_tokens_per_active_s", "prefill_preemptions",
    "decode_tokens", "decode_steps", "decode_request_rows",
    "decode_active_s", "decode_span_s", "decode_tokens_per_active_s",
    "decode_preemptions",
    "mixed_steps", "mixed_step_time_s", "total_steps",
    "total_step_time_s", "total_scheduled_tokens",
    "ttft_mean_s", "ttft_p50_s", "ttft_p99_s",
    "tpot_mean_s", "tpot_p50_s", "tpot_p99_s",
    "e2e_mean_s", "e2e_p50_s", "e2e_p99_s",
    "colocated_preemptions", "preemptions_total", "result_json",
]

POOL_COLUMNS = [
    "scenario", "dataset", "context", "load", "scale", "policy", "pool",
    "backend_role", "phase", "steps", "request_rows",
    "prefill_tokens", "decode_tokens", "scheduled_tokens",
    "prefill_active_s", "decode_active_s", "step_time_s", "span_s",
    "prefill_tokens_per_active_s", "decode_tokens_per_active_s",
    "policy_name", "preemptions", "gamma", "cap", "tau",
    "windows_finalized", "decisions", "last_error", "result_json",
]


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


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
    return {
        "mean_s": mean,
        "p50_s": by_percentile.get(50),
        "p99_s": by_percentile.get(99),
    }


def _pool_role(pool_name, runtime_entry=None):
    if isinstance(runtime_entry, dict):
        role = runtime_entry.get("backend_role")
        if isinstance(role, str) and role:
            return role
    prefix = str(pool_name).split("-", 1)[0]
    if prefix in ("prefill", "decode"):
        return prefix
    return "colocated"


def _step_duration(row):
    start = _number(row.get("start_time_s"))
    end = _number(row.get("end_time_s"))
    if start is None or end is None or end <= start:
        return 0.0
    return end - start


def phase_metrics_from_payload(payload):
    if not isinstance(payload, dict):
        raise TypeError("payload must be a JSON object")
    progress = payload.get("scheduler_progress") or {}
    summary = progress.get("summary") or {}
    series = progress.get("series") or []
    prefill_steps = decode_steps = mixed_steps = total_steps = 0
    prefill_request_rows = decode_request_rows = 0
    prefill_active_s = decode_active_s = mixed_step_time_s = 0.0
    total_step_time_s = 0.0
    prefill_first_start = decode_first_start = None
    prefill_last_end = decode_last_end = None
    prefill_tokens_sum = decode_tokens_sum = 0.0
    for row in series:
        prefill_tokens = _number(row.get("prefill_tokens")) or 0.0
        decode_tokens = _number(row.get("decode_tokens")) or 0.0
        prefill_tokens_sum += prefill_tokens
        decode_tokens_sum += decode_tokens
        duration = _step_duration(row)
        total_steps += 1
        total_step_time_s += duration
        has_prefill = prefill_tokens > 0
        has_decode = decode_tokens > 0
        start = _number(row.get("start_time_s"))
        end = _number(row.get("end_time_s"))
        if has_prefill:
            prefill_steps += 1
            prefill_active_s += duration
            prefill_request_rows += int(row.get("prefill_request_count") or 0)
            if start is not None:
                prefill_first_start = (start if prefill_first_start is None
                                       else min(prefill_first_start, start))
            if end is not None:
                prefill_last_end = (end if prefill_last_end is None
                                    else max(prefill_last_end, end))
        if has_decode:
            decode_steps += 1
            decode_active_s += duration
            decode_request_rows += int(row.get("decode_request_count") or 0)
            if start is not None:
                decode_first_start = (start if decode_first_start is None
                                      else min(decode_first_start, start))
            if end is not None:
                decode_last_end = (end if decode_last_end is None
                                   else max(decode_last_end, end))
        if has_prefill and has_decode:
            mixed_steps += 1
            mixed_step_time_s += duration
    prefill_tokens = _number(summary.get("prefill_tokens"))
    if prefill_tokens is None:
        prefill_tokens = prefill_tokens_sum
    decode_tokens = _number(summary.get("decode_tokens"))
    if decode_tokens is None:
        decode_tokens = decode_tokens_sum
    total_scheduled_tokens = _number(summary.get("scheduled_tokens"))
    if total_scheduled_tokens is None:
        total_scheduled_tokens = prefill_tokens + decode_tokens
    prefill_token_share = (
        prefill_tokens / total_scheduled_tokens
        if total_scheduled_tokens > 0 else None)
    prefill_span_s = (
        max(0.0, prefill_last_end - prefill_first_start)
        if prefill_first_start is not None and prefill_last_end is not None
        else 0.0)
    decode_span_s = (
        max(0.0, decode_last_end - decode_first_start)
        if decode_first_start is not None and decode_last_end is not None
        else 0.0)
    prefill_tokens_per_active_s = (
        prefill_tokens / prefill_active_s if prefill_active_s > 0 else None)
    decode_tokens_per_active_s = (
        decode_tokens / decode_active_s if decode_active_s > 0 else None)

    runtime = payload.get("scheduler_runtime") or {}
    prefill_preemptions = decode_preemptions = colocated_preemptions = 0.0
    for pool_name, entry in runtime.items():
        if not isinstance(entry, dict):
            continue
        stats = entry.get("scheduling_policy") or {}
        preemptions = _number(stats.get("preemptions")) or 0.0
        role = _pool_role(pool_name, entry)
        if role == "prefill":
            prefill_preemptions += preemptions
        elif role == "decode":
            decode_preemptions += preemptions
        else:
            colocated_preemptions += preemptions

    distributions = (payload.get("metrics") or {}).get(
        "latency_distributions") or {}
    ttft = _distribution_stats(distributions.get("ttft_s"))
    tpot = _distribution_stats(distributions.get("tpot_s"))
    e2e = _distribution_stats(distributions.get("latency_s"))
    return {
        "completed": _number(summary.get("completed_requests")),
        "prefill_tokens": prefill_tokens,
        "prefill_token_share": prefill_token_share,
        "prefill_steps": prefill_steps,
        "prefill_request_rows": prefill_request_rows,
        "prefill_active_s": prefill_active_s,
        "prefill_span_s": prefill_span_s,
        "prefill_tokens_per_active_s": prefill_tokens_per_active_s,
        "prefill_preemptions": prefill_preemptions,
        "decode_tokens": decode_tokens,
        "decode_steps": decode_steps,
        "decode_request_rows": decode_request_rows,
        "decode_active_s": decode_active_s,
        "decode_span_s": decode_span_s,
        "decode_tokens_per_active_s": decode_tokens_per_active_s,
        "decode_preemptions": decode_preemptions,
        "mixed_steps": mixed_steps,
        "mixed_step_time_s": mixed_step_time_s,
        "total_steps": int(summary.get("step_count") or total_steps),
        "total_step_time_s": total_step_time_s,
        "total_scheduled_tokens": total_scheduled_tokens,
        "ttft_mean_s": ttft.get("mean_s"),
        "ttft_p50_s": ttft.get("p50_s"),
        "ttft_p99_s": ttft.get("p99_s"),
        "tpot_mean_s": tpot.get("mean_s"),
        "tpot_p50_s": tpot.get("p50_s"),
        "tpot_p99_s": tpot.get("p99_s"),
        "e2e_mean_s": e2e.get("mean_s"),
        "e2e_p50_s": e2e.get("p50_s"),
        "e2e_p99_s": e2e.get("p99_s"),
        "colocated_preemptions": colocated_preemptions,
        "preemptions_total": (
            prefill_preemptions + decode_preemptions
            + colocated_preemptions),
    }


def pool_metrics_from_payload(payload):
    if not isinstance(payload, dict):
        raise TypeError("payload must be a JSON object")
    progress = payload.get("scheduler_progress") or {}
    series = progress.get("series") or []
    runtime = payload.get("scheduler_runtime") or {}
    pools = {}
    for row in series:
        step_id = str(row.get("step_id") or "")
        pool = step_id.split(":", 1)[0] if ":" in step_id else "unknown"
        item = pools.setdefault(pool, {
            "steps": 0,
            "request_rows": 0,
            "prefill_tokens": 0.0,
            "decode_tokens": 0.0,
            "scheduled_tokens": 0.0,
            "prefill_active_s": 0.0,
            "decode_active_s": 0.0,
            "step_time_s": 0.0,
            "first_start_s": None,
            "last_end_s": None,
        })
        prefill_tokens = _number(row.get("prefill_tokens")) or 0.0
        decode_tokens = _number(row.get("decode_tokens")) or 0.0
        duration = _step_duration(row)
        item["steps"] += 1
        item["request_rows"] += int(row.get("request_count") or 0)
        item["prefill_tokens"] += prefill_tokens
        item["decode_tokens"] += decode_tokens
        item["scheduled_tokens"] += prefill_tokens + decode_tokens
        item["step_time_s"] += duration
        if prefill_tokens > 0:
            item["prefill_active_s"] += duration
        if decode_tokens > 0:
            item["decode_active_s"] += duration
        start = _number(row.get("start_time_s"))
        end = _number(row.get("end_time_s"))
        if start is not None:
            item["first_start_s"] = (
                start if item["first_start_s"] is None
                else min(item["first_start_s"], start))
        if end is not None:
            item["last_end_s"] = (
                end if item["last_end_s"] is None
                else max(item["last_end_s"], end))
    result = []
    for pool_name in sorted(pools):
        item = pools[pool_name]
        runtime_entry = runtime.get(pool_name)
        role = _pool_role(pool_name, runtime_entry)
        if role in ("prefill", "decode"):
            phase = role
        elif (item["prefill_tokens"] > 0 and item["decode_tokens"] > 0):
            phase = "mixed"
        elif item["prefill_tokens"] > 0:
            phase = "prefill"
        elif item["decode_tokens"] > 0:
            phase = "decode"
        else:
            phase = "idle"
        span_s = (
            item["last_end_s"] - item["first_start_s"]
            if item["first_start_s"] is not None
            and item["last_end_s"] is not None else 0.0)
        stats = {}
        if isinstance(runtime_entry, dict):
            stats = runtime_entry.get("scheduling_policy") or {}
        result.append({
            "pool": pool_name,
            "backend_role": role,
            "phase": phase,
            "steps": item["steps"],
            "request_rows": item["request_rows"],
            "prefill_tokens": item["prefill_tokens"],
            "decode_tokens": item["decode_tokens"],
            "scheduled_tokens": item["scheduled_tokens"],
            "prefill_active_s": item["prefill_active_s"],
            "decode_active_s": item["decode_active_s"],
            "step_time_s": item["step_time_s"],
            "span_s": span_s,
            "prefill_tokens_per_active_s": (
                item["prefill_tokens"] / item["prefill_active_s"]
                if item["prefill_active_s"] > 0 else None),
            "decode_tokens_per_active_s": (
                item["decode_tokens"] / item["decode_active_s"]
                if item["decode_active_s"] > 0 else None),
            "policy_name": stats.get("policy"),
            "preemptions": _number(stats.get("preemptions")),
            "gamma": _number(stats.get("gamma")),
            "cap": _number(stats.get("cap")),
            "tau": _number(stats.get("tau")),
            "windows_finalized": _number(stats.get("windows_finalized")),
            "decisions": _number(stats.get("decisions")),
            "last_error": stats.get("last_error"),
        })
    return result


def _expand_summary_paths(values):
    paths = []
    for value in values or []:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                paths.append(Path(part))
    return paths


def _write_rows(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect(summary_paths, out_csv, out_pool_csv):
    phase_rows = []
    pool_rows = []
    for summary_path in summary_paths:
        with summary_path.open(newline="") as stream:
            summary_rows = list(csv.DictReader(stream))
        for source in summary_rows:
            base = {
                "scenario": source.get("scenario"),
                "dataset": source.get("dataset"),
                "context": source.get("context"),
                "load": source.get("load"),
                "scale": source.get("scale"),
                "policy": source.get("policy"),
                "status": source.get("status"),
                "requests": source.get("requests"),
                "num_steps": source.get("num_steps"),
                "elapsed_s": source.get("elapsed_s"),
                "result_json": source.get("result_json"),
            }
            payload = None
            if source.get("status") in ("ok", "cached"):
                try:
                    payload = json.loads(
                        Path(source["result_json"]).read_text())
                except (OSError, ValueError, KeyError):
                    payload = None
            if payload is None:
                phase_rows.append(base)
                continue
            phase = phase_metrics_from_payload(payload)
            row = {**base, **phase}
            phase_rows.append(row)
            for pool in pool_metrics_from_payload(payload):
                pool_rows.append({**base, **pool})
    _write_rows(out_csv, PHASE_COLUMNS, phase_rows)
    _write_rows(out_pool_csv, POOL_COLUMNS, pool_rows)
    return phase_rows, pool_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", action="append", required=True,
        help="summary.csv path(s); repeat or comma-separate")
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-pool-csv", default=None)
    args = parser.parse_args(argv)
    summary_paths = _expand_summary_paths(args.summary)
    for path in summary_paths:
        if not path.is_file():
            raise SystemExit(f"missing summary file: {path}")
    base_dir = summary_paths[0].parent
    out_csv = Path(args.out_csv) if args.out_csv else base_dir / "phase_metrics.csv"
    out_pool_csv = (
        Path(args.out_pool_csv) if args.out_pool_csv
        else out_csv.with_name("phase_pool_metrics.csv"))
    phase_rows, pool_rows = collect(summary_paths, out_csv, out_pool_csv)
    print(f"phase rows: {len(phase_rows)} -> {out_csv}")
    print(f"pool rows: {len(pool_rows)} -> {out_pool_csv}")
    for row in phase_rows:
        if row.get("status") not in ("ok", "cached"):
            continue
        print(
            f"{row.get('scenario'):9s} {row.get('dataset'):15s} "
            f"{str(row.get('load') or '-'):8s} {row.get('policy'):9s} "
            f"P={row.get('prefill_tokens'):.0f}tok/"
            f"{row.get('prefill_active_s'):.2f}s "
            f"({row.get('prefill_tokens_per_active_s'):.0f} tok/s) "
            f"D={row.get('decode_tokens'):.0f}tok/"
            f"{row.get('decode_active_s'):.2f}s "
            f"({row.get('decode_tokens_per_active_s'):.0f} tok/s) "
            f"TTFT={row.get('ttft_mean_s'):.4f}s "
            f"TPOT={row.get('tpot_mean_s'):.4f}s "
            f"mixed={row.get('mixed_steps')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
