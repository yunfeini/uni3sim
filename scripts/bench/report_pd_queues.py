"""Audit native PD sweep and pool the individual requests across replica clocks."""

import csv
import json
import math
from collections import defaultdict

import numpy as np
import sweep_pd_queues as run
from report_long_servegen_v28 import STAGES, metrics

ROOT = run.ROOT
FIELDS = ("e2e_mean_ms", "e2e_p99_ms", "ttft_mean_ms", "tpot_mean_ms", "wall_tps")


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def collect(*, pilot=False):
    methods = ("fcfs", "V28", "V29", "uniboost") if pilot else run.METHODS
    baselines = ("fcfs", "uniboost") if pilot else run.METHODS[:4]
    prefix = "pilot_" if pilot else ""
    groups = defaultdict(list)
    records = []
    streams = {}
    seen = {}
    for k, (ds, q, i, load, scale, delay, lane) in (
        (limit, lane_data) for limit in run.LIMITS for lane_data in run.streams(limit)
    ):
        if pilot and (ds != "burstgpt2_full" or q * k != 8 or load != "medium"):
            continue
        name = f"{ds}_q{q}_l{i}_{load}"
        for m in methods:
            file = (
                run.directory(k)
                / "pd_disagg"
                / name
                / "results"
                / f"{name}_s{scale:g}_{m}.json"
            )
            raw = json.loads(file.read_bytes())
            sha = raw["arrival_process"]["request_stream_sha256"]
            assert sha and streams.setdefault((k, name), sha) == sha
            pools = raw["scheduler_runtime"]
            assert set(pools) == {"prefill-0", "decode-0"}
            stats = [r.get("scheduling_policy", {}) for r in pools.values()]
            assert all(not s.get("last_error") for s in stats)
            if m in ("sjf", "srpt"):
                assert all(
                    s["predictor_mode"] == "online_causal" and s["policy"] == m
                    for s in stats
                )
            paths = pools["prefill-0"]["audit_paths"]
            ids = {r["request_id"]: r for r in lane}
            assert len(paths) == len(lane) and {p["request_id"] for p in paths} == set(
                ids
            )
            base = {"source": ds, "queues": q, "limit": k, "load": load, "method": m}
            records.append(
                dict(
                    **base,
                    lane=i,
                    scale=scale,
                    offset_s=delay,
                    requests=len(lane),
                    stream=sha,
                    preemptions=sum(s.get("preemptions", 0) or 0 for s in stats),
                    p_windows=stats[0].get("windows_finalized"),
                    d_windows=stats[1].get("windows_finalized"),
                    file=str(file.relative_to(ROOT)),
                )
            )
            for p in paths:
                r = ids[p["request_id"]]
                for field in ("arrival", "finish", "p_start", "p_end", "handoff"):
                    p[field] += delay
                expected = (r["arrival_s"] - lane[0]["arrival_s"]) / scale + delay
                assert abs(p["arrival"] - expected) < 0.0001
                assert math.isclose(p["e2e"], p["finish"] - p["arrival"], abs_tol=1e-8)
                assert min(p[k] for k in STAGES) >= -1e-9
                assert math.isclose(p["e2e"], sum(p[k] for k in STAGES), abs_tol=1e-8)
                if r["output_tokens"] == 1:
                    p["tpot"] = None
                else:
                    assert p["tpot"] is not None and p["tpot"] >= 0
                assert (
                    abs(
                        seen.setdefault((ds, q, k, load, r["request_id"]), expected)
                        - expected
                    )
                    < 1e-7
                )
                groups[ds, q, k, load, m].append(
                    dict(
                        **base,
                        lane=i,
                        **p,
                        input_tokens=r["input_tokens"],
                        output_tokens=r["output_tokens"],
                    )
                )
    assert (len(records), len(groups), len(streams)) == (
        (28, 12, 7) if pilot else (1512, 648, 189)
    )
    write(prefix + "audit.csv", records)
    results = {}
    paths = []
    for key, group in groups.items():
        ds, q, k, load, m = key
        group.sort(key=lambda r: (r["arrival"], r["request_id"]))
        assert len(group) == len({r["request_id"] for r in group}) == 144
        actual = sum(r["output_tokens"] for r in group) / (
            group[-1]["arrival"] - group[0]["arrival"]
        )
        assert math.isclose(actual, run.offered(ds, q, k, load), rel_tol=0.0001)
        paths.extend(group)
        cohort = [r for r in group if int(r["request_id"].split(":")[-1]) >= 664]
        assert len(cohort) == 120
        for period, part in (("test", cohort), ("full", group)):
            d = metrics(part)
            results[ds, q, k, load, m, period] = dict(
                source=ds,
                queues=q,
                limit=k,
                load=load,
                method=m,
                period=period,
                actual_full_output_tps=actual,
                relative_load=run.LOADS[load],
                slots=q * k,
                offered_output_tps=run.offered(ds, q, k, load),
                **d,
            )
    write(prefix + "requests.csv", paths)
    delta = []
    for (ds, q, k, load, m, period), r in results.items():
        for b in baselines:
            ref = results[ds, q, k, load, b, period]
            delta.append(
                dict(
                    source=ds,
                    queues=q,
                    limit=k,
                    load=load,
                    method=m,
                    period=period,
                    baseline=b,
                    **{k + "_pct": 100 * (r[k] / ref[k] - 1) for k in FIELDS},
                )
            )
    write(prefix + "cells.csv", list(results.values()))
    write(prefix + "paired.csv", delta)
    summary = []
    for m in methods:
        for b in baselines:
            rows = [
                r
                for r in delta
                if r["period"] == "test" and r["method"] == m and r["baseline"] == b
            ]
            assert len(rows) == (3 if pilot else 81)
            summary.append(
                dict(
                    method=m,
                    baseline=b,
                    cells=len(rows),
                    **{
                        k + "_pct": np.mean([r[k + "_pct"] for r in rows])
                        for k in FIELDS
                    },
                    mean_wins=sum(r["e2e_mean_ms_pct"] < -1e-6 for r in rows),
                    p99_wins=sum(r["e2e_p99_ms_pct"] < -1e-6 for r in rows),
                    risk=sum(
                        r["e2e_p99_ms_pct"] > 1 or r["wall_tps_pct"] < -1 for r in rows
                    ),
                )
            )
    write(prefix + "summary.csv", summary)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    collect(pilot=parser.parse_args().pilot)
