"""Aggregate request paths on a single P/D pair using virtual clock times."""

import math
from itertools import pairwise
from statistics import mean

STAGES = ("p_wait", "p_run", "kv_wait", "link_wait", "transfer", "d_wait", "d_run")


def request_paths(requests, result):
    trace = result.schedule_trace
    routes = {
        d.request_id: d.decision_time_s
        for d in trace.route_decisions
        if d.stage == "prefill_to_decode"
    }
    transfers = {}
    for tr in trace.transfers:
        if tr.payload != "kv":
            continue
        for rid in tr.request_ids:
            if rid in transfers:
                raise ValueError("expected one physical KV transfer per handoff")
            transfers[rid] = (tr.start_time_s, tr.end_time_s)
    starts, finishes = {}, {}
    for entry in trace.entries:
        step = entry.backend_step
        pool = step.schedule.pool_name
        for r in step.schedule.requests:
            starts.setdefault((pool, r.request_id), entry.start_time_s)
        for rid in step.finished_request_ids:
            finishes[pool, rid] = entry.end_time_s
    paths = []
    for r in requests:
        rid = r.request_id
        p = ("prefill-0", rid)
        d = ("decode-0", rid)
        times = [r.arrival_time_s, starts[p], finishes[p]]
        if r.output_tokens == 1:
            if rid in transfers or rid in routes or d in starts:
                raise ValueError("single token handoff")
            times.extend([times[-1]] * 5)
        else:
            times.extend([routes[rid], *transfers[rid], starts[d], finishes[d]])
        parts = [b - a for a, b in pairwise(times)]
        metric = result.metrics.requests[rid]
        duration = metric.latency_s
        if min(parts) < -1e-10 or not math.isclose(sum(parts), duration, abs_tol=1e-9):
            raise ValueError("inconsistent PD path or nonzero host delivery")
        paths.append(dict(request_id=rid, arrival=times[0], finish=times[-1],
                          p_start=times[1], p_end=times[2], handoff=times[3],
                          handed_off=rid in routes, e2e=duration, ttft=getattr(metric, "ttft_s", None), tpot=getattr(metric, "tpot_s", None),
                          **dict(zip(STAGES, parts, strict=True))))
    return paths


def aggregate(requests, result):
    records = request_paths(requests, result)
    paths = [(r["e2e"], [r[s] for s in STAGES]) for r in records]
    paths.sort(key=lambda item: item[0])
    # Attribute the actual interpolated tail requests, not independent stage P99s.
    pos = 0.99 * (len(paths) - 1)
    i = int(pos)
    agg = {}
    for j, name in enumerate(STAGES):
        column = [p[j] for _, p in paths]
        agg[name + "_mean_s"] = mean(column)
        agg[name + "_tail_s"] = column[i] + (pos - i) * (
            column[math.ceil(pos)] - column[i]
        )
    return {
        **agg,
        "handoffs": sum(r["handed_off"] for r in records),
        "blocked": sum(p[2] > 1e-10 for _, p in paths),
        "requests": len(paths),
    }
