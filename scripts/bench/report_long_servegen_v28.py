"""Audit continuous native simulation results and export paired path statistics."""

import csv
import itertools
import math

import long_servegen_v28 as run
import numpy as np
from validate_servegen_v26 import audit_history

from src.serving.schedule.policy import neural_rank
from src.serving.schedule.policy.pd_times import STAGES

root = run.root


def verify_gamma(paths, role, records):
    """Check all feasible splits of simultaneous completions across a boundary.

    vLLM iterates a set of finished IDs, calling note_completion before
    advancing the clock. The persisted paths omit this within-step order.
    """
    pre = role == "prefill"
    key = "p_end" if pre else "finish"
    ordered = sorted([p for p in paths if pre or p["handed_off"]], key=lambda p: p[key])

    def service(p):
        return (p["input_tokens"] + (1 if pre else p["output_tokens"])) / 250

    prefix = [0]
    options = {0: [()]}
    for rec in records:
        end = prefix[-1] + rec["samples"]
        if not prefix[-1] <= end <= len(ordered):
            raise ValueError("invalid completion count")
        prefix.append(end)
        if end in options:
            continue
        if end < len(ordered) and ordered[end - 1][key] == ordered[end][key]:
            t = ordered[end][key]
            left = sum(p[key] < t for p in ordered)
            tied = [service(p) for p in ordered if p[key] == t]
            options[end] = [
                tuple(service(p) for p in ordered[:left]) + v
                for v in itertools.combinations(tied, end - left)
            ]
        else:
            options[end] = [tuple(map(service, ordered[:end]))]
    # One choice per distinct boundary, reused at the 12-window lookback.
    for chosen in itertools.product(*options.values()):
        samples = dict(zip(options, chosen, strict=True))
        gamma = 0.1
        for j, w in enumerate(records, 1):
            pooled = list(samples[prefix[j]])
            for item in samples[prefix[max(0, j - 12)]]:
                pooled.remove(item)
            if len(pooled) != w["gamma_samples"]:
                raise ValueError("unmatched gamma history")
            if len(pooled) >= 2:
                lo, hi = np.quantile(pooled, [0.95, 0.99])
                gamma = np.clip(
                    0.8 * gamma + 0.2 * np.log(5) / max(hi - lo, 1e-9), 1e-5, 10
                )
            if abs(gamma - w["gamma"]) > 1e-9:
                break
        else:
            return sum(len(values) > 1 for values in options.values())
    raise AssertionError("no feasible completion order matches gamma history")


keys = (
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "ttft_mean_ms",
    "ttft_p99_ms",
    "tpot_mean_ms",
    "tpot_p99_ms",
    "batch_tps",
    "out_tps",
    "wall_tps",
    "req_s",
)
names = ("source", "load", "method")
spans = {
    "warm": (0, 2),
    "test": (2, 12),
    "first": (2, 7),
    "last": (7, 12),
    **{f"b{i:02d}": (i, i + 1) for i in range(12)},
}


def write(name, rows):
    with (root / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def occupied(paths):
    end = 0.0
    total = 0.0
    for p in sorted(paths, key=lambda r: r["arrival"]):
        total += max(0, p["finish"] - max(end, p["arrival"]))
        end = max(end, p["finish"])
    return total


def tail(paths):
    ordered = sorted(paths, key=lambda r: r["e2e"])
    pos = (len(ordered) - 1) * 0.99
    i = int(pos)
    j = math.ceil(pos)
    return {
        k + "_at_p99_ms": 1000
        * ((1 - pos + i) * ordered[i][k] + (pos - i) * ordered[j][k])
        for k in STAGES
    }


def metrics(paths):
    start = min(r["arrival"] for r in paths)
    end = max(r["finish"] for r in paths)
    busy = occupied(paths)
    batches = {}
    for r in paths:
        batches.setdefault(r.get("block", 0), []).append(r)
    batch_s = occupied(
        [
            {
                "arrival": min(p["arrival"] for p in group),
                "finish": max(p["finish"] for p in group),
            }
            for group in batches.values()
        ]
    )
    n = len(paths)
    x = sum(p["input_tokens"] for p in paths)
    y = sum(p["output_tokens"] for p in paths)
    stats = {
        "n": n,
        "start_s": start,
        "end_s": end,
        "wall_s": end - start,
        "busy_s": busy,
        "batch_s": batch_s,
        "batch_tps": y / batch_s,
        "input_tokens": x,
        "output_tokens": y,
        "req_s": n / (end - start),
        "out_tps": y / busy,
        "wall_tps": y / (end - start),
        "total_wall_tps": (x + y) / (end - start),
        "handoffs": sum(p["handed_off"] for p in paths),
        "blocked": sum(p["kv_wait"] > 1e-10 for p in paths),
    }
    for k in ("e2e", "ttft", "tpot", *STAGES):
        values = np.array([p[k] for p in paths if p[k] is not None]) * 1000
        if k == "tpot":
            stats["tpot_n"] = len(values)
        for suffix, fn in [
            ("mean", np.mean),
            ("p50", np.median),
            ("p90", lambda a: np.percentile(a, 90)),
            ("p95", lambda a: np.percentile(a, 95)),
            ("p99", lambda a: np.percentile(a, 99)),
            ("max", np.max),
        ]:
            stats[k + "_" + suffix + "_ms"] = float(fn(values)) if len(values) else None
    parts = tail(paths)
    np.testing.assert_allclose(sum(parts.values()), stats["e2e_p99_ms"], atol=1e-5)
    stats.update(parts)
    return stats


def check_prefill(events, paths, raw, local):
    """Recover the unserved prompt suffix from independent simulator counters."""
    steps = [
        s
        for s in raw["scheduler_progress"]["series"]
        if s["step_id"].startswith("prefill-0:")
    ]
    runtime = raw["scheduler_runtime"]["prefill-0"]
    budget = int(runtime["max_num_batched_tokens"])
    if budget != local["model"]["budget"]:
        raise ValueError("unexpected budget")
    pending = {}
    issued = 0
    for step in sorted(steps, key=lambda s: s["start_time_s"]):
        t = step["start_time_s"]
        carry = sum(r["input_tokens"] for r in paths if r["p_start"] < t) - issued
        if not 0 <= carry < budget:
            raise ValueError("invalid partial prompt balance")
        pending[t] = budget - carry
        issued += step["scheduled_tokens"]
    if issued != sum(p["input_tokens"] for p in paths):
        raise ValueError("prefill total mismatch")
    swaps = cuts = 0
    for e in events:
        ids = e["candidates"]
        actual = [rid for rid in e["dispatch"] if rid in ids]
        policy = (
            dict(local, model=dict(local["model"], budget=e["available"]))
            if "available" in e
            else local
        )
        expected = neural_rank.decision(e["x"], e["free"], policy, None)
        chosen = [ids[i] for i in expected["selected"]]
        sizes = {r["request_id"]: r["input_tokens"] for r in paths}
        available = pending[e["t"]]
        costs = np.array([sizes[rid] for rid in chosen])
        executed = chosen[: int(np.sum(np.cumsum(costs) - costs < available))]
        if actual != executed or set(actual) != {
            r["request_id"] for r in paths if r["p_start"] == e["t"]
        }:
            raise ValueError("actual prefix disagrees with residual budget")
        if "available" in e and e["available"] != available:
            raise ValueError("recorded budget differs from step counters")
        if "available" in e:
            swaps += neural_rank.verify(e, local, None)
        else:
            for k, v in expected.items():
                np.testing.assert_allclose(e[k], v, rtol=0, atol=1e-9)
            swaps += expected["action"]
        cuts += len(e["selected"]) > len(actual)
    return swaps, cuts


def native(key, rows, job, *, minimum_windows=11):
    _, raw, pools = run.ref.checked(*job)
    cfg = job[1]["spec"].get("phase_gate", {}).get("decode_event")
    base = dict(zip(names, key, strict=True))
    paths = pools["prefill-0"]["pd_paths"]
    mapping = {p["request_id"]: p for p in paths}
    if len(paths) != len(rows) or len(mapping) != len(rows):
        raise ValueError("lost requests")
    paths = []
    for i, row in enumerate(rows):
        p = mapping[row["request_id"]]
        if (
            abs(p["arrival"] - row["arrival_s"]) > 1e-6
            or min(p[k] for k in STAGES) < -1e-9
        ):
            raise ValueError("path mismatch")
        paths.append(
            dict(
                **base,
                block=i // run.size,
                index=i,
                **p,
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
            )
        )
    audit = dict(
        base,
        stream=raw["arrival_process"]["request_stream_sha256"],
        requests=len(paths),
        duration_s=max(p["finish"] for p in paths),
        overlaps=sum(
            max(p["finish"] for p in paths[:j]) > paths[j]["arrival"]
            for j in range(run.size, len(paths), run.size)
        ),
    )
    windows = []
    audit["budget_cuts"] = None
    for role in ("prefill", "decode"):
        pool = pools[role + "-0"]
        rec = pool["window_records"]
        if (
            len(rec) < minimum_windows
            or len(rec) != pool["windows_finalized"]
            or any(r["window"] != i for i, r in enumerate(rec))
        ):
            raise ValueError("missing update history")
        audit[role + "_tied_boundaries"] = verify_gamma(paths, role, rec)
        gamma = [0.1] + [r["gamma"] for r in rec]
        changes = sum(abs(a - b) > 1e-10 for a, b in itertools.pairwise(gamma))
        for row in rec:
            windows.append(
                dict(
                    **base,
                    role=role,
                    **{
                        k: row.get(k)
                        for k in (
                            "window",
                            "t",
                            "arrivals",
                            "samples",
                            "gamma_samples",
                            "gamma",
                        )
                    },
                )
            )
        audit.update(
            {
                role + "_windows": len(rec),
                role + "_gamma_changes": changes,
                role + "_gamma_end": gamma[-1],
                role + "_preemptions": pool["preemptions"],
            }
        )
        total = swaps = None
        if cfg:
            local = neural_rank.role_config(cfg, role)
            traj = pool["phase_gate"]["trajectory"]
            if key[2] != "V25":
                audit_history([dict(e, role=role) for e in traj])
            total = len(traj)
            if role == "prefill":
                swaps, audit["budget_cuts"] = check_prefill(traj, paths, raw, local)
            else:
                swaps = sum(neural_rank.verify(e, local, None) for e in traj)
            if (
                total != pool["phase_gate"]["events"]
                or swaps != pool["phase_gate"]["reorders"]
            ):
                raise ValueError("action count mismatch")
        audit[role + "_events"] = total
        audit[role + "_swaps"] = swaps
    return paths, audit, windows


def pair(rows):
    refs = {
        (r["source"], r["load"], r["span"]): r
        for r in rows
        if r["method"] == "uniboost"
    }
    for r in rows:
        ref = refs[r["source"], r["load"], r["span"]]
        for k in keys:
            r[k + "_pct"] = (
                100 * (r[k] / ref[k] - 1) if ref[k] and r[k] is not None else None
            )
        r["unsafe"] = int(r["e2e_p99_ms_pct"] > 1.0 or r["batch_tps_pct"] < -1.0)


def report():
    by_cell = {}
    audits = []
    windows = []
    summary = []
    for key, data, job in run.jobs():
        paths, audit, hist = native(key, data, job)
        by_cell[key] = paths
        audits.append(audit)
        windows.extend(hist)
        for span, (i, j) in spans.items():
            summary.append(
                dict(
                    zip(names, key, strict=True),
                    span=span,
                    **metrics(paths[i * run.size : j * run.size]),
                )
            )
        print(key, flush=True)
    if len(by_cell) != 24:
        raise ValueError("incomplete grid")
    for r in audits:
        matches = [
            a for a in audits if a["source"] == r["source"] and a["load"] == r["load"]
        ]
        if len(matches) != 4 or len({a["stream"] for a in matches}) != 1:
            raise ValueError("different request streams")
    pair(summary)
    all_paths = []
    for (ds, load, _), paths in by_cell.items():
        for r, ref in zip(paths, by_cell[ds, load, "uniboost"], strict=True):
            if any(
                r[k] != ref[k]
                for k in ("request_id", "arrival", "input_tokens", "output_tokens")
            ):
                raise ValueError("unmatched request")
            for k in ("e2e", "ttft", "tpot", *STAGES):
                r[k + "_diff_ms"] = (r[k] - ref[k]) * 1000 if r[k] is not None else None
            all_paths.append(r)
    sensitivity = []
    for (ds, load, m), paths in by_cell.items():
        if m == "uniboost":
            continue
        ref = by_cell[ds, load, "uniboost"]
        changes = []
        for omit in range(2, 12):

            def subset(records, skip=omit):
                return metrics(
                    [p for p in records if p["block"] >= 2 and p["block"] != skip]
                )

            a, b = subset(paths), subset(ref)
            changes.append({k: 100 * (a[k] / b[k] - 1) for k in keys})
        for k in keys:
            values = [d[k] for d in changes]
            sensitivity.append(
                {
                    "source": ds,
                    "load": load,
                    "method": m,
                    "metric": k,
                    "omit_min_pct": min(values),
                    "omit_max_pct": max(values),
                    "sign_flip": int(min(values) < -1e-6 and max(values) > 1e-6),
                }
            )
    write("sensitivity.csv", sensitivity)
    aggregate = []
    for name in ("all", "high", "low", *run.sources):
        for method in run.methods:
            group = [
                r
                for r in summary
                if r["method"] == method
                and name in ("all", r["source"], r["load"])
                and r["span"] == "test"
            ]
            aggregate.append(
                dict(
                    panel=name,
                    method=method,
                    cells=len(group),
                    unsafe=sum(r["unsafe"] for r in group),
                    **{
                        k + "_pct": np.mean([r[k + "_pct"] for r in group])
                        for k in keys
                    },
                )
            )
    write("paths.csv", all_paths)
    write("audit.csv", audits)
    write("gamma.csv", windows)
    write("summary.csv", aggregate)
    write("cells.csv", [r for r in summary if r["span"] == "test"])
    write("periods.csv", summary)


if __name__ == "__main__":
    report()
