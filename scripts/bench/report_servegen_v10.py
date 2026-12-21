"""Audit frozen external streams and report matched effects, including output throughput."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import eval_servegen_v9 as ev
import external_servegen_v10 as ext
import numpy as np
import servegen_calibration as cal
import train_servegen_v10 as train
from compare_replicas import merge
from report_phase_study import METRICS
from residual_actor import MARGIN

TPS = "output_token_throughput_per_s"


def effect(pairs):
    if not pairs:
        raise ValueError("empty comparison")
    delta = np.array([a["reward"] - b["reward"] for a, b in pairs])
    r = {
        "n": len(pairs),
        "wins": int((delta > 1e-8).sum()),
        "ties": int((abs(delta) <= 1e-8).sum()),
        "losses": int((delta < -1e-8).sum()),
        "delta_reward": delta.mean(),
    }
    for k in (*METRICS, TPS):
        diff = [100 * (a[k] / b[k] - 1) for a, b in pairs if a[k] is not None and b[k]]
        r[k + "_pct"] = np.mean(diff) if diff else None
    # Episode comparisons describe realized losses, not single-intervention labels.
    losses = np.array(
        [
            [
                1000 * (a["e2e_mean_s"] - b["e2e_mean_s"]),
                1000 * (a["e2e_p99_s"] - b["e2e_p99_s"]),
                b[TPS] - a[TPS],
            ]
            for a, b in pairs
        ]
    )
    if not np.isfinite(losses).all():
        raise ValueError("invalid episode metrics")
    harm = losses > train.THRESHOLDS
    for index, k in enumerate(("mean", "tail", "throughput")):
        r[k + "_harms"] = int(harm[:, index].sum())
    r["multiple_harms"] = int((harm.sum(1) >= 2).sum())
    r["any_harm"] = int(harm.any(1).sum())
    return r


def summarize(rows, methods):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["dataset"], r["start"], r["queues"], r["load"], r["scenario"])
        if r["policy"] in groups[key]:
            raise ValueError("duplicate policy")
        groups[key][r["policy"]] = r
    if not groups or any(set(g) != set(methods) for g in groups.values()):
        raise ValueError("missing method")
    out = []
    for ref in methods:
        if ref == "joint":
            continue
        bins = defaultdict(list)
        for (ds, start, q, load, sc), g in groups.items():
            pair = (g["joint"], g[ref])
            sources = ["all", ds]
            if ds.startswith("burstgpt"):
                sources.append("burstgpt")
            for source in sources:
                for scenario in ("all", sc):
                    # Marginals and crossed load/queue strata, with each window kept distinct.
                    for count, level, offset in [
                        (0, "all", -1),
                        (q, "all", -1),
                        (0, load, -1),
                        (q, load, -1),
                        (0, "all", start),
                    ]:
                        bins[source, scenario, count, level, offset].append(pair)
        for (ds, sc, q, level, start), pairs in sorted(bins.items()):
            out.append(
                {
                    "reference": ref,
                    "dataset": ds,
                    "scenario": sc,
                    "queues": q,
                    "load": level,
                    "start": start,
                    **effect(pairs),
                }
            )
    return out


def decision_counts(records, policies):
    """Hold the joint actor's history fixed to separate training and inference effects."""
    counts = defaultdict(Counter)
    for _, rec in records.values():
        payload = json.loads(Path(rec["result_json"]).read_text())
        for pool in ext.phase.rr.grid.policy_stats_by_pool(payload).values():
            phase = pool["phase_gate"]
            role = phase["role"]
            for s in phase["trajectory"]:
                base = s["base_action"]
                plain, _, _ = policies[role].residual.decide(
                    s["features"], s["items"], base
                )
                pred = s["prediction"]
                eligible = role == "prefill" or s["admission_change"]
                raw = eligible and pred[0] > MARGIN and sum(pred[1:]) > 0
                joint = s["action"] != base
                if joint and not raw:
                    raise ValueError("nonnegative risk penalty enabled an override")
                counts[role].update(
                    eligible=int(eligible),
                    penalty_veto=int(raw and not joint),
                    weight_disagreement=int(raw != (plain != base)),
                    plain_only=int(plain != base and not joint),
                    joint_only=int(plain == base and joint),
                )
    return counts


def verify(a, start):
    blocks = ext.external(a, start)
    folder = a.root / f"external_{start}"
    groups = ev.ev.lanes(folder, ext.METHODS)
    if set(groups) != {
        (*key[:4], m) for key in ext.contexts(start) for m in ext.METHODS
    }:
        raise ValueError("incomplete external cohort")
    policies = {
        (sc, m): ev.gates(train.config(a, sc, m), sc)
        for sc in ext.phase.rr.grid.DEFAULT_SCENARIOS
        for m in ("risk", "joint", "plain")
    }
    rows, usage = [], []
    with TemporaryDirectory() as tmp:
        for key, records in sorted(groups.items()):
            ds, sc, q, load, name = key
            block = blocks[ds]
            row, sig = merge(key, records)
            scale = ext.phase.rr.grid.LOAD_SCALES[ds][load]
            if row["completed_requests"] != len(block):
                raise ValueError("incomplete requests")
            for lane, (digest, rate, offset) in enumerate(sig):
                _, expected, _ = ext.phase.rr.lane_trace(
                    Path(tmp), ds, block[lane::q], 1.0
                )
                rec = records[str(lane)][1]
                if (
                    expected != digest
                    or abs(rate - scale) > 1e-8
                    or abs(
                        offset
                        - (block[lane]["arrival_s"] - block[0]["arrival_s"]) / scale
                    )
                    > 1e-8
                    or not Path(rec["result_json"]).resolve().is_relative_to(folder)
                ):
                    raise ValueError("source or offset mismatch")
                with open(rec["log"]) as stream:
                    cmd = stream.readline()
                target = (
                    str(ext.phase.rr.ACTOR / "actor.npz")
                    if name == "v19"
                    else json.dumps(
                        train.config(a, sc, name)["phase_gate"], sort_keys=True
                    )
                )
                if target not in cmd:
                    raise ValueError("unexpected policy")
            if name != "v19":
                events = ev.replay(policies[sc, name], records, own=True)
                counts = (
                    decision_counts(records, policies[sc, "plain"])
                    if name == "joint"
                    else {}
                )
                for role in policies[sc, name]:
                    matched = [e for e in events if e["role"] == role]
                    usage.append(
                        {
                            "dataset": ds,
                            "start": start,
                            "scenario": sc,
                            "queues": q,
                            "load": load,
                            "policy": name,
                            "role": role,
                            "events": len(matched),
                            "overrides": sum(e["override"] for e in matched),
                            **{
                                k: counts.get(role, {}).get(k, 0)
                                if name == "joint"
                                else None
                                for k in (
                                    "eligible",
                                    "penalty_veto",
                                    "weight_disagreement",
                                    "plain_only",
                                    "joint_only",
                                )
                            },
                        }
                    )
            rows.append({"start": start, **row})
    train.lock(a)
    return rows, usage


def report(a):
    rows, usage = [], []
    for start in train.STARTS:
        batch, events = verify(a, start)
        rows.extend(batch)
        usage.extend(events)
    effects = summarize(rows, ext.METHODS)
    cal.write(a.root / "external.csv", rows)
    cal.write(a.root / "external_effects.csv", effects)
    cal.write(a.root / "external_usage.csv", usage)
    for r in effects:
        if (
            r["dataset"] in ("all", "burstgpt", "azure_full")
            and r["start"] == -1
            and r["queues"] == 0
            and r["load"] == "all"
        ):
            print(
                r["reference"],
                r["dataset"],
                r["scenario"],
                r["wins"],
                r["ties"],
                r["losses"],
                *(
                    round(r[k], 6)
                    for k in (
                        "delta_reward",
                        "e2e_mean_s_pct",
                        "e2e_p99_s_pct",
                        TPS + "_pct",
                    )
                ),
            )


def validation(a):
    train.lock(a)
    windows = ev.ref.fresh(a.v9)
    expected = {
        (ds, sc, load) for ds, sc, _, load, _ in ev.ref.sim.grid(windows, "validation")
    }
    rows = []
    for q in (1, 2):
        seen = set()
        with (a.root / f"validation_q{q}.csv").open() as f:
            for r in csv.DictReader(f):
                if int(r["queues"]) != q or int(r["completed_requests"]) != 24:
                    raise ValueError("invalid validation run")
                seen.add((r["dataset"], r["scenario"], r["load"]))
                for k in ("reward", *METRICS, TPS):
                    r[k] = float(r[k]) if r[k] else None
                r["queues"] = q
                r["start"] = 0
                rows.append(r)
        if seen != expected:
            raise ValueError("incomplete validation cohort")
    cal.write(
        a.root / "validation_effects.csv",
        summarize(rows, ("joint", "risk", "plain", "updated", "split_ppo")),
    )


if __name__ == "__main__":
    args = train.options()
    if args.stage != "validation":
        report(args)
    if args.stage != "external":
        validation(args)
