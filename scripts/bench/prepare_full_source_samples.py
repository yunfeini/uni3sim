#!/usr/bin/env python3
"""Prepare full-source, equal-spacing trace samples covering both endpoints.

Unlike ``prepare_policy_trace.py`` (which slices two 600 s blocks per source),
this script scans the complete raw source CSV and selects ``--sample-count``
rows at equal rank-index spacing over the time-sorted valid rows.  The first
and last valid rows are always selected, so the sample spans the complete
source timeline from start to end while preserving the original relative
arrival-time structure (the proportion of requests in fast/slow periods).

Rows that cannot be simulated by the model (input_tokens >= --max-model-len)
and malformed/token-less rows are excluded from the valid index sequence and
reported in the manifest.  Output trace rows keep the canonical production
trace schema; one extra audit column ``source_offset_s`` stores the original
source-relative timestamp in seconds.

For comparability with the prior 600 s-block protocol, arrival_s is divided
by a per-source uniform factor so that, at the legacy arrival-rate scale of
each dataset, the sampled trace keeps the legacy block's mean arrival rate.
The factor and original span are recorded in manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prepare_policy_trace import _SOURCES, _parse_time, _predictor, _sha256  # noqa: E402

_LEGACY = {
    "burstgpt2": {
        "dataset": "burstgpt2_b2880", "block_index": 2880,
        "scales": [16.0, 64.0]},
    "burstgpt3": {
        "dataset": "burstgpt3_b10610", "block_index": 10610,
        "scales": [8.0, 32.0]},
    "azure": {
        "dataset": "azure_b336", "block_index": 336,
        "scales": [0.1, 1.0]},
}


def _parse_count_text(text: str):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return int(round(value))


def _header_indices(path: Path, spec: dict) -> tuple[int, int, int]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
    names = (spec["time_col"], spec["input_col"], spec["output_col"])
    missing = [name for name in names if name not in header]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}; have {header}")
    return (header.index(spec["time_col"]),
            header.index(spec["input_col"]),
            header.index(spec["output_col"]))


def _scan_valid_counts(path: Path, spec: dict, max_model_len: int):
    """Pass 1: count all valid rows and exclusion categories."""
    time_i, input_i, output_i = _header_indices(path, spec)
    rows_total = 0
    valid = 0
    invalid = 0
    excluded_long_input = 0
    token_rows_bad = 0
    print(f"  pass 1: scanning {path} ...", flush=True)
    started = time.time()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        for row in reader:
            rows_total += 1
            try:
                inp = _parse_count_text(row[input_i])
                out = _parse_count_text(row[output_i])
            except IndexError:
                invalid += 1
                continue
            if inp is None or out is None or inp < 1 or out < 1:
                invalid += 1
                continue
            if inp >= max_model_len:
                excluded_long_input += 1
                token_rows_bad += 1
                continue
            valid += 1
            if rows_total % 5000000 == 0:
                print(f"    {rows_total} rows read, valid={valid}", flush=True)
    print(f"    rows={rows_total} valid={valid} invalid={invalid} "
          f"excluded_long_input={excluded_long_input} "
          f"elapsed={time.time() - started:.1f}s", flush=True)
    return {
        "rows_total": rows_total,
        "valid_rows": valid,
        "invalid_rows": invalid,
        "excluded_input_ge_max_model_len": excluded_long_input,
    }


def _select_rows(path: Path, spec: dict, max_model_len: int,
                 target_indices: list[int]):
    """Pass 2: stream valid rows and materialize the evenly spaced indices."""
    time_i, input_i, output_i = _header_indices(path, spec)
    wanted = {index: order for order, index in enumerate(target_indices)}
    selected = [None] * len(target_indices)
    valid_index = 0
    next_target_pos = 0
    print(f"  pass 2: selecting {len(target_indices)} rows ...", flush=True)
    started = time.time()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        for row_number, row in enumerate(reader, start=2):
            try:
                inp = _parse_count_text(row[input_i])
                out = _parse_count_text(row[output_i])
            except IndexError:
                continue
            if inp is None or out is None or inp < 1 or out < 1:
                continue
            if inp >= max_model_len:
                continue
            if next_target_pos < len(target_indices) and \
                    valid_index == target_indices[next_target_pos]:
                stamp_text = row[time_i]
                stamp = _parse_time(stamp_text, spec["time_kind"])
                if stamp is None:
                    raise SystemExit(
                        f"{path} row {row_number}: invalid timestamp "
                        f"{stamp_text!r} at valid index {valid_index}")
                selected[wanted[valid_index]] = (
                    valid_index, stamp, stamp_text, inp, out, row_number)
                next_target_pos += 1
                if next_target_pos == len(target_indices):
                    valid_index += 1
                    break
            valid_index += 1
    if any(item is None for item in selected):
        raise SystemExit(
            f"{path}: selected only "
            f"{sum(item is not None for item in selected)}/"
            f"{len(target_indices)} target rows")
    for prev, cur in zip(selected, selected[1:]):
        if cur[1] < prev[1]:
            raise SystemExit(
                f"{path}: selected timestamps decrease "
                f"({cur[1]} < {prev[1]}); source must be time-sorted")
    print(f"    selected {len(selected)} rows in {time.time() - started:.1f}s",
          flush=True)
    return selected, wanted


def _legacy_base_rate(legacy_manifest: Path, spec: dict) -> float:
    manifest = json.loads(legacy_manifest.read_text())
    for block in manifest.get("blocks", []):
        if (block.get("source") == spec["source"]
                and block.get("block_index") == spec["block_index"]):
            span = float(block["block_span_s"])
            if span <= 0:
                break
            return float(block["request_count"]) / span
    raise SystemExit(
        f"legacy block {spec['source']}/{spec['block_index']} not found "
        f"in {legacy_manifest}")


def _prepare_source(dbs_root: Path, source: str, sample_count: int,
                    max_model_len: int, output_dir: Path,
                    legacy_manifest: Path):
    source_spec = _SOURCES[source]
    legacy = dict(source_spec, source=source, **_LEGACY[source])
    path = dbs_root / source_spec["path"]
    print(f"=== {source}: {path} ===", flush=True)
    scan = _scan_valid_counts(path, source_spec, max_model_len)
    total_valid = scan["valid_rows"]
    if total_valid <= 0:
        raise SystemExit(f"{path}: no valid rows")
    actual_count = min(sample_count, total_valid)
    if actual_count == 1:
        target_indices = [0]
    else:
        target_indices = [
            int(round(i * (total_valid - 1) / (actual_count - 1)))
            for i in range(actual_count)]
        target_indices = list(dict.fromkeys(target_indices))
        if len(target_indices) != actual_count:
            raise SystemExit(
                f"{path}: spacing produced {len(target_indices)} unique "
                f"indices, expected {actual_count}")
    selected, _ = _select_rows(
        path, source_spec, max_model_len, target_indices)
    first_stamp = selected[0][1]
    last_stamp = selected[-1][1]
    source_span_s = last_stamp - first_stamp
    base_rate = _legacy_base_rate(legacy_manifest, legacy)
    compress_factor = base_rate * source_span_s / actual_count
    prepared_span_s = source_span_s / compress_factor

    rows = []
    for order, (valid_index, stamp, stamp_text, inp, out,
                row_number) in enumerate(selected):
        source_offset = stamp - first_stamp
        arrival = source_offset / compress_factor
        rows.append({
            "arrival_s": arrival,
            "source_offset_s": source_offset,
            "input_tokens": inp,
            "output_tokens": out,
            "request_id": f"{source}_full:{order:06d}",
            "success": 1,
            "_valid_index": valid_index,
            "_row_number": row_number,
            "_timestamp_text": stamp_text,
        })
    # rows are already time sorted; keep canonical arrival_s ascending
    if any(b["arrival_s"] < a["arrival_s"] for a, b in zip(rows, rows[1:])):
        raise SystemExit(f"{source}: sampled arrival_s is not non-decreasing")
    for row in rows:
        row["arrival_s"] = round(row["arrival_s"], 6)

    trace_name = f"{source}_full.csv"
    trace_path = output_dir / trace_name
    with trace_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "arrival_s", "input_tokens", "output_tokens",
            "prefix_hit_tokens", "request_id", "success",
            "source_offset_s",
        ))
        for row in rows:
            writer.writerow((
                f"{row['arrival_s']:.6f}", row["input_tokens"],
                row["output_tokens"], 0, row["request_id"], 1,
                f"{row['source_offset_s']:.6f}",
            ))

    predictor_rows = [
        (row["arrival_s"], row["input_tokens"], row["output_tokens"])
        for row in rows]
    predictor = _predictor(predictor_rows)
    predictor_name = f"{source}_full_predictor.json"
    predictor_path = output_dir / predictor_name
    predictor_path.write_text(
        json.dumps(predictor, indent=2, sort_keys=True) + "\n")

    input_values = [row["input_tokens"] for row in rows]
    output_values = [row["output_tokens"] for row in rows]
    total_tokens = [inp + out for inp, out in zip(input_values, output_values)]
    input_sum = sum(input_values)
    output_sum = sum(output_values)
    mean_total = sum(total_tokens) / len(total_tokens)
    prepared_span = rows[-1]["arrival_s"] - rows[0]["arrival_s"]
    record = {
        "source": source,
        "block_index": 0,
        "trace_csv": trace_name,
        "trace_csv_sha256": _sha256(trace_path),
        "predictor_json": predictor_name,
        "predictor_json_sha256": _sha256(predictor_path),
        "request_count": actual_count,
        "block_span_s": prepared_span,
        "block_sec": None,
        "block_start_s": None,
        "mean_total_tokens": mean_total,
        "original_source": source,
        "original_source_csv": str(path),
        "original_source_sha256": _sha256(path),
        "original_span_s": source_span_s,
        "rows_total": scan["rows_total"],
        "valid_rows_total": total_valid,
        "invalid_rows": scan["invalid_rows"],
        "excluded_input_ge_max_model_len":
            scan["excluded_input_ge_max_model_len"],
        "max_model_len": max_model_len,
        "sample_count_requested": sample_count,
        "sample_count": actual_count,
        "sampling_protocol": (
            "time-sorted valid rows; equal rank-index spacing "
            "(round(linspace(0, valid_rows-1, sample_count))); "
            "first and last valid rows required"),
        "sample_indices_first_last": [target_indices[0],
                                      target_indices[-1]],
        "sample_valid_row_index_first": selected[0][0],
        "sample_valid_row_index_last": selected[-1][0],
        "first_source_timestamp": selected[0][2],
        "last_source_timestamp": selected[-1][2],
        "first_source_row_number": selected[0][5],
        "last_source_row_number": selected[-1][5],
        "first_source_offset_s": selected[0][1] - first_stamp,
        "last_source_offset_s": selected[-1][1] - first_stamp,
        "time_compress_factor": compress_factor,
        "prepared_span_s": prepared_span,
        "legacy_block": {
            "dataset": _LEGACY[source]["dataset"],
            "source": source,
            "block_index": legacy["block_index"],
            "scales": _LEGACY[source]["scales"],
            "base_rate_rps": base_rate,
            "effective_rates_rps": [
                base_rate * scale for scale in _LEGACY[source]["scales"]],
        },
        "predictor": {
            "kind": "uni3sim empirical 32-bin E[response|input] table",
            "built_from": "this sampled trace",
            "sample_count": predictor["sample_count"],
            "input_range": [min(predictor["bin_edges"]),
                            max(predictor["bin_edges"])],
        },
        "input_tokens_total": input_sum,
        "output_tokens_total": output_sum,
        "mean_input_tokens": input_sum / actual_count,
        "mean_output_tokens": output_sum / actual_count,
        "max_input_tokens": max(input_values),
        "max_output_tokens": max(output_values),
        "sample_indices": target_indices,
    }
    print(
        f"  wrote {trace_path.name}: rows={actual_count} "
        f"orig_span={source_span_s:.1f}s prepared_span={prepared_span:.2f}s "
        f"compress={compress_factor:.3f} mean_total={mean_total:.1f} "
        f"base_rate={base_rate:.4f}/s "
        f"rates={[round(base_rate * s, 4) for s in _LEGACY[source]['scales']]}",
        flush=True)
    return source_spec, scan, record


def main(argv=None):
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dbs-root", default="/data4/nyf/workspace/DBS",
        help="directory containing data/*.csv raw sources")
    parser.add_argument(
        "--legacy-manifest",
        default=str(repo_root /
                    "experiment_logs/serving/policy_bench/traces/"
                    "manifest.json"),
        help="manifest for legacy 600 s blocks used to match arrival rates")
    parser.add_argument(
        "--output-dir",
        default=str(repo_root /
                    "experiment_logs/serving/policy_bench/"
                    "full_source_traces"))
    parser.add_argument("--sample-count", type=int, default=2000)
    parser.add_argument(
        "--sources", default="burstgpt2,burstgpt3,azure",
        help="comma list of raw source names")
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args(argv)
    if args.sample_count < 1:
        raise SystemExit("--sample-count must be >= 1")
    sources = [part.strip() for part in args.sources.split(",")
               if part.strip()]
    for source in sources:
        if source not in _SOURCES:
            raise SystemExit(
                f"unknown source {source!r}; known={sorted(_SOURCES)}")
    if not sources:
        raise SystemExit("no sources requested")
    dbs_root = Path(args.dbs_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_manifest = Path(args.legacy_manifest).resolve()

    manifest = {
        "generated_by": "scripts/bench/prepare_full_source_samples.py",
        "protocol": (
            "full raw source coverage via equal-spacing rank sampling; "
            "first and last valid rows required; arrival_s uniformly "
            "compressed to preserve legacy block mean arrival rate at each "
            "legacy arrival-rate scale"),
        "sample_count_requested": args.sample_count,
        "max_model_len": args.max_model_len,
        "legacy_manifest": str(legacy_manifest),
        "predictor_provenance": (
            "uni3sim 32-bin empirical E[response|input] table generated "
            "from sampled rows by prepare_policy_trace._predictor"),
        "sources": {},
        "blocks": [],
    }
    for source in sources:
        source_spec, scan, record = _prepare_source(
            dbs_root, source, args.sample_count, args.max_model_len,
            output_dir, legacy_manifest)
        manifest["sources"][source] = {
            "path": str(dbs_root / source_spec["path"]),
            "sha256": record["original_source_sha256"],
            "rows_total": scan["rows_total"],
            "valid_rows": scan["valid_rows"],
            "invalid_rows": scan["invalid_rows"],
            "excluded_input_ge_max_model_len":
                scan["excluded_input_ge_max_model_len"],
            "original_span_s": record["original_span_s"],
            "sample_count": record["sample_count"],
        }
        manifest["blocks"].append(record)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
