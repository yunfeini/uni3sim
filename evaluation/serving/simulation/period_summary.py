"""Aggregate completed, drained periods without persisting per-request content."""

import math
from statistics import mean

import numpy as np


def summarize(requests, metrics, spec):
    period = float(spec["seconds"])
    groups = spec["groups"]
    if period <= 0 or not math.isfinite(period) or not groups:
        raise ValueError("invalid period definition")
    times = [[] for _ in groups]
    for request in requests:
        t = request.arrival_time_s
        j = math.floor(t / period)
        metric = metrics[request.request_id]
        if not 0 <= j < len(times) or t + metric.latency_s >= (j + 1) * period:
            raise ValueError("undrained or out-of-range period")
        times[j].append((t, metric, request.output_tokens))
    sizes = (
        spec["size"] if isinstance(spec["size"], list) else [spec["size"]] * len(groups)
    )
    if any(not ts or len(ts) != n for ts, n in zip(times, sizes, strict=True)):
        raise ValueError("incomplete period")
    output = {}
    for name in dict.fromkeys(groups):
        selected = [ts for ts, key in zip(times, groups, strict=True) if key == name]
        busy = sum(
            max(t + m.latency_s for t, m, _ in ts) - min(t for t, _, _ in ts)
            for ts in selected
        )
        records = [m for ts in selected for _, m, _ in ts]
        latencies = [m.latency_s for m in records]
        tpots = [m.tpot_s for m in records if m.tpot_s is not None]
        output[name] = {
            "e2e": mean(latencies),
            "p99": float(np.percentile(latencies, 99)),
            "ttft": mean(m.ttft_s for m in records),
            "tpot": mean(tpots) if tpots else None,
            "n": len(records),
            "busy_s": busy,
            "out_tps": sum(n for ts in selected for _, _, n in ts) / busy,
        }
    return output
