#!/usr/bin/env python3
"""Convert DBS trace CSVs into uni3sim production-trace blocks.

Each source (BurstGPT_2, BurstGPT_3, Azure conv week) is sliced into
deterministic ``--block-sec`` (default 600 s) blocks; one block per
equal-width slot at 1/3 and 2/3 of the source is emitted (override with
``--blocks-per-source``/``--slot-fractions``).  Blocks carry the canonical
successful-request columns the production-trace reader expects::

    arrival_s,input_tokens,output_tokens,prefix_hit_tokens,request_id,success

``arrival_s`` is relative to the block start, ``prefix_hit_tokens`` is
always 0 and ``success`` always 1 (the filters that produced the source
files already kept successful requests).  Alongside every block we write a
32-bin ``E[response | input]`` predictor used by the sjf/srpt/v10 policies
and a ``manifest.json`` with sha256 digests and runner reader options.

Only reads the DBS sources; never modifies them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path

_PREDICTOR_BINS = 32
_COLUMNS = ("arrival_s", "input_tokens", "output_tokens",
            "prefix_hit_tokens", "request_id", "success")

_SOURCES = {
    "burstgpt2": {
        "path": "data/BurstGPT_2.csv",
        "time_col": "Timestamp",
        "input_col": "Request tokens",
        "output_col": "Response tokens",
        "time_kind": "seconds",
    },
    "burstgpt3": {
        "path": "data/BurstGPT_3.csv",
        "time_col": "Timestamp",
        "input_col": "Request tokens",
        "output_col": "Response tokens",
        "time_kind": "seconds",
    },
    "azure": {
        "path": "data/AzureLLMInferenceTrace_conv_1week.csv",
        "time_col": "TIMESTAMP",
        "input_col": "ContextTokens",
        "output_col": "GeneratedTokens",
        "time_kind": "iso",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_time(text: str, kind: str) -> float | None:
    try:
        if kind == "iso":
            return datetime.fromisoformat(text.strip()).timestamp()
        return float(text)
    except (TypeError, ValueError):
        return None


def _parse_count(text: str) -> int | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return int(round(value))


def _scan_source(path: Path, spec: dict,
                 block_sec: float) -> tuple[dict, "_BlockIndex"]:
    """First pass: validate the header, count per-block requests."""
    index: _BlockIndex | None = None
    first: float | None = None
    last: float | None = None
    rows = dropped = kept = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or ()
        for name in (spec["time_col"], spec["input_col"],
                     spec["output_col"]):
            if name not in fields:
                raise SystemExit(
                    f"{path}: missing column {name!r}; have {list(fields)}")
        for row in reader:
            rows += 1
            stamp = _parse_time(row[spec["time_col"]], spec["time_kind"])
            inp = _parse_count(row[spec["input_col"]])
            out = _parse_count(row[spec["output_col"]])
            if stamp is None or inp is None or out is None:
                dropped += 1
                continue
            if inp < 1 or out < 1:
                dropped += 1
                continue
            if first is None:
                first = stamp
                index = _BlockIndex(first, block_sec)
            if last is not None and stamp < last:
                raise SystemExit(
                    f"{path}: timestamps decrease ({stamp} < {last}); "
                    "pre-sort the source before preparing blocks")
            last = stamp
            index.add(stamp)
            kept += 1
    if first is None or last is None or index is None:
        raise SystemExit(f"{path}: no valid rows")
    scan = {"first": first, "last": last,
            "span": max(last - first, 0.0),
            "rows": rows, "dropped": dropped}
    return scan, index


class _BlockIndex:
    def __init__(self, first: float, block_sec: float):
        self.first = first
        self.block_sec = block_sec
        self.counts: dict[int, int] = {}

    def index(self, stamp: float) -> int:
        return max(int((stamp - self.first) // self.block_sec), 0)

    def add(self, stamp: float) -> None:
        bucket = self.index(stamp)
        self.counts[bucket] = self.counts.get(bucket, 0) + 1


def _choose_blocks(index: _BlockIndex, span: float, block_sec: float,
                   count: int, fractions: tuple[float, ...],
                   min_requests: int) -> list[int]:
    n_blocks = max(int(span // block_sec) + 1, 1)
    chosen: list[int] = []
    for fraction in fractions:
        start = min(max(int(fraction * n_blocks), 0), n_blocks - 1)
        candidates = sorted(
            (idx for idx in range(n_blocks) if idx not in chosen),
            key=lambda idx: (abs(idx - start), idx))
        pick = None
        for idx in candidates:
            if index.counts.get(idx, 0) >= min_requests:
                pick = idx
                break
        if pick is None and candidates:
            pick = max(candidates, key=lambda idx: index.counts.get(idx, 0))
        if pick is not None and pick not in chosen:
            chosen.append(pick)
        if len(chosen) >= count:
            break
    return chosen


def _collect_block(path: Path, spec: dict, first: float, block_sec: float,
                   block_index: int, max_requests: int,
                   seed: int) -> list[tuple[float, int, int]]:
    lo = first + block_index * block_sec
    hi = lo + block_sec
    rows: list[tuple[float, int, int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            stamp = _parse_time(row[spec["time_col"]], spec["time_kind"])
            inp = _parse_count(row[spec["input_col"]])
            out = _parse_count(row[spec["output_col"]])
            if (stamp is None or inp is None or out is None
                    or inp < 1 or out < 1):
                continue
            if stamp < lo:
                continue
            if stamp >= hi:
                # timestamps are monotone: no later row belongs to the block
                break
            rows.append((stamp - lo, inp, out))
    rows.sort(key=lambda item: item[0])
    if max_requests and len(rows) > max_requests:
        rng = random.Random(f"{seed}:{block_index}")
        picks = sorted(rng.sample(range(len(rows)), max_requests))
        rows = [rows[i] for i in picks]
    return rows


def _predictor(rows: list[tuple[float, int, int]]) -> dict:
    inputs = [float(inp) for _, inp, _ in rows]
    outputs = [float(out) for _, _, out in rows]
    quantiles = [i / _PREDICTOR_BINS for i in range(_PREDICTOR_BINS + 1)]
    ordered = sorted(inputs)
    edges: list[float] = []
    for q in quantiles:
        position = q * (len(ordered) - 1)
        lower = int(math.floor(position))
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        edges.append(ordered[lower] * (1.0 - weight)
                     + ordered[upper] * weight)
    # Strict increase is required by the vendored SizePredictor; fall back to
    # an even grid when quantiles collapse (discrete or near-constant sizes).
    if any(b <= a for a, b in zip(edges, edges[1:])):
        low, high = min(inputs), max(inputs)
        if high - low < 1.0:
            low, high = low - 0.5, high + 0.5
        edges = [low + (high - low) * i / _PREDICTOR_BINS
                 for i in range(_PREDICTOR_BINS + 1)]
    totals = [0.0] * _PREDICTOR_BINS
    counts = [0] * _PREDICTOR_BINS
    for inp, out in zip(inputs, outputs):
        bucket = 0
        while bucket < _PREDICTOR_BINS - 1 and inp >= edges[bucket + 1]:
            bucket += 1
        totals[bucket] += out
        counts[bucket] += 1
    global_mean = sum(outputs) / len(outputs)
    means: list[float | None] = [
        (totals[i] / counts[i]) if counts[i] else None
        for i in range(_PREDICTOR_BINS)]
    for i in range(_PREDICTOR_BINS):
        if means[i] is not None:
            continue
        nearest = min(
            (j for j in range(_PREDICTOR_BINS) if means[j] is not None),
            key=lambda j: abs(j - i), default=None)
        means[i] = means[nearest] if nearest is not None else global_mean
    return {
        "bin_edges": [float(edge) for edge in edges],
        "bin_means": [float(mean) for mean in means],
        "sample_count": len(rows),
        "bin_sample_counts": counts,
    }


def _write_block(output_dir: Path, source: str, block_index: int,
                 rows: list[tuple[float, int, int]]) -> dict:
    stem = f"{source}_b{block_index}"
    trace_path = output_dir / f"{stem}.csv"
    with trace_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_COLUMNS)
        for order, (arrival, inp, out) in enumerate(rows):
            writer.writerow([f"{arrival:.6f}", inp, out, 0,
                             f"{stem}:{order:06d}", 1])
    predictor = _predictor(rows)
    predictor_path = output_dir / f"{stem}_predictor.json"
    predictor_path.write_text(
        json.dumps(predictor, indent=2, sort_keys=True) + "\n")
    span = rows[-1][0] - rows[0][0] if len(rows) > 1 else 0.0
    mean_total = sum(inp + out for _, inp, out in rows) / len(rows)
    return {
        "source": source,
        "block_index": block_index,
        "block_sec": None,  # filled by caller
        "block_start_s": None,
        "block_span_s": span,
        "request_count": len(rows),
        "mean_total_tokens": mean_total,
        "trace_csv": trace_path.name,
        "trace_csv_sha256": _sha256(trace_path),
        "predictor_json": predictor_path.name,
        "predictor_json_sha256": _sha256(predictor_path),
    }


_READER_OPTIONS = {
    "trace_format": "csv",
    "trace_time_unit": "s",
    "trace_arrival_field": "arrival_s",
    "trace_input_tokens_field": "input_tokens",
    "trace_output_tokens_field": "output_tokens",
    "trace_prefix_hit_tokens_field": "prefix_hit_tokens",
    "trace_request_id_field": "request_id",
    "trace_success_filter_mode": "field_equals",
    "trace_success_field": "success",
    "trace_success_value_json": '"1"',
    "trace_success_provenance": (
        "source rows already restricted to successful requests; the "
        "preparer emits success=1 on every row"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbs-root", default="/data4/nyf/workspace/DBS")
    parser.add_argument(
        "--output-dir",
        default="experiment_logs/serving/policy_bench/traces",
        help="destination directory (relative paths resolve under the "
             "uni3sim repository root)")
    parser.add_argument("--sources",
                        default=",".join(_SOURCES),
                        help="comma-separated subset of "
                             f"{','.join(_SOURCES)}")
    parser.add_argument("--block-sec", type=float, default=600.0)
    parser.add_argument("--blocks-per-source", type=int, default=2)
    parser.add_argument("--slot-fractions", default="1/3,2/3")
    parser.add_argument("--min-requests", type=int, default=100)
    parser.add_argument(
        "--max-requests", type=int, default=0,
        help="uniformly subsample each block to at most this many requests "
             "(0 keeps every row; the bench driver rescales arrivals)")
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args(argv)

    dbs_root = Path(args.dbs_root).resolve()
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    names = [name.strip() for name in args.sources.split(",") if name.strip()]
    unknown = [name for name in names if name not in _SOURCES]
    if unknown:
        raise SystemExit(f"unknown sources: {unknown}")
    fractions = tuple(
        float(part) if "/" not in part else
        float(part.split("/")[0]) / float(part.split("/")[1])
        for part in args.slot_fractions.split(","))
    if not fractions:
        raise SystemExit("--slot-fractions must not be empty")
    if args.block_sec <= 0 or args.blocks_per_source <= 0:
        raise SystemExit("--block-sec and --blocks-per-source must be positive")

    manifest: dict = {
        "generated_by": "scripts/bench/prepare_policy_trace.py",
        "dbs_root": str(dbs_root),
        "protocol": {
            "block_sec": args.block_sec,
            "blocks_per_source": args.blocks_per_source,
            "slot_fractions": list(fractions),
            "min_requests": args.min_requests,
            "max_requests_per_block": args.max_requests,
            "columns": list(_COLUMNS),
        },
        "reader_options": dict(_READER_OPTIONS),
        "sources": {},
        "blocks": [],
    }
    for name in names:
        spec = _SOURCES[name]
        path = dbs_root / spec["path"]
        if not path.is_file():
            raise SystemExit(f"missing source: {path}")
        scan, index = _scan_source(path, spec, args.block_sec)
        chosen = _choose_blocks(
            index, scan["span"], args.block_sec, args.blocks_per_source,
            fractions, args.min_requests)
        if not chosen:
            raise SystemExit(f"{name}: no usable {args.block_sec:g}s block")
        manifest["sources"][name] = {
            "path": str(path),
            "sha256": _sha256(path),
            "rows_read": scan["rows"],
            "rows_invalid": scan["dropped"],
            "rows_used": sum(index.counts.values()),
            "span_s": scan["span"],
            "block_candidates": len(index.counts),
        }
        for block_index in chosen:
            rows = _collect_block(
                path, spec, scan["first"], args.block_sec, block_index,
                args.max_requests, args.seed)
            if not rows:
                raise SystemExit(
                    f"{name}: block {block_index} unexpectedly empty")
            record = _write_block(output_dir, name, block_index, rows)
            record["block_sec"] = args.block_sec
            record["block_start_s"] = block_index * args.block_sec
            record["lambda_rps"] = (
                record["request_count"] / record["block_span_s"]
                if record["block_span_s"] > 0 else
                float(record["request_count"]))
            manifest["blocks"].append(record)
            print(f"{name} block {block_index}: {len(rows)} requests, "
                  f"span {record['block_span_s']:.1f}s, "
                  f"mean total tokens {record['mean_total_tokens']:.1f}")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
