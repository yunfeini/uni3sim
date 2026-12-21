"""Audit native runs on each matched stream and summarize paired changes."""

import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import eval_servegen_v9 as replay
import long_compare_servegen_v16 as long
import report_servegen_v16 as native
import warm_compare_servegen_v16 as warm
from compare_replicas import merge

study = long.study
rr, train, exp, root = study.rr, study.train, study.exp, study.ROOT
CO, PD = long.CO, long.PD
NAMES = {"fcfs": "FCFS", "sjf": "SJF", "uniboost": "UniBoost"}
METRICS = ("e2e_ms", "p99_ms", "out_tps", "ttft_ms", "tpot_ms")
KEY = ("suite", "scenario", "source", "slice", "queues", "load")


def checked(args, cell, trace):
    path, digest, meta = trace
    ds, sc, method = cell["dataset"], cell["scenario"], cell["policy"]
    cfg, policy = rr.grid._policy_config_and_policy(args, cell["spec"])
    folder = Path(args.out_dir) / ds
    stem = f"{ds}_s{cell['scale']:g}_{method}"
    f = folder / "results" / (stem + ".json")
    argv = rr.grid._runner_argv(
        args,
        path,
        digest,
        cell["scale"],
        policy,
        cfg,
        f.with_name("." + f.stem + ".tmp.json"),
    )
    with (folder / "logs" / (stem + ".log")).open() as log:
        if log.readline().strip() != " ".join(argv) or exp.sg.sha(path) != digest:
            raise ValueError(f"stale launch {f}")
    raw = json.loads(f.read_text())
    pools = rr.grid.policy_stats_by_pool(raw)
    if set(pools) != ({"main"} if sc == CO else {"prefill-0", "decode-0"}):
        raise ValueError(f"invalid topology {f}")
    if any(
        p["policy"] != policy
        or p.get("last_error")
        or (policy == "sjf" and p["predictor_mode"] != "online_causal")
        for p in pools.values()
    ):
        raise ValueError(f"wrong policy {f}")
    if (
        raw["scheduler_progress"]["summary"]["completed_requests"] != meta["requests"]
        or raw["request_source"]["trace"]["source_sha256"] != digest
        or raw["arrival_process"]["arrival_rate_scale"] != cell["scale"]
    ):
        raise ValueError(f"unpaired {f}")
    return f, raw, pools


def observation(suite, sc, source, start, q, load, scale, method, n, s, preempt):
    return {
        "suite": suite,
        "scenario": sc,
        "source": source,
        "slice": start,
        "queues": q,
        "load": load,
        "scale": scale,
        "method": NAMES.get(method, method),
        "n": n,
        "e2e_ms": s["e2e"] * 1000,
        "p99_ms": s["p99"] * 1000,
        "out_tps": s["out_tps"],
        "ttft_ms": s["ttft"] * 1000,
        "tpot_ms": s["tpot"] * 1000,
        "reward": s["reward"],
        "preemptions": preempt,
    }


def replay_v16(pools, cfg):
    events = pools["prefill-0"]["phase_gate"]["subset_events"]
    acted = set()
    for e in events:
        n, lp = native.old.actor.decide(e["obs"], window=e["window"], **cfg)
        if e["action"] != n or lp is not None or e["window"] in acted:
            raise ValueError("wrong V16 action")
        held = (
            []
            if not n
            else [e["candidates"][i] for i in native.old.actor.caps(e["obs"])[n - 1]]
        )
        if held != e["held"]:
            raise ValueError("wrong identities")
        if n:
            acted.add(e["window"])
    return len(events), len(acted)


def boost_order(cases, gamma, pools=("prefill-0", "main")):
    """Count arrival-order inversions before admission, not executed swaps."""
    import sys

    sys.path.insert(0, str(rr.ROOT))
    from src.serving.schedule.policy.keys import quantize, uniboost_key

    result = []
    by_group = {(r["client"], r["pool"], r["window"]): r["gamma"] for r in gamma}
    for c, w in cases.items():
        for pool in pools:
            for j in range(exp.WARM, exp.WINDOWS):
                g = by_group[c, pool, j - 1]
                batch = w["rows"][j * exp.N : (j + 1) * exp.N]
                keys = [
                    uniboost_key(r["arrival_s"], r["input_tokens"], gamma=g, rate=250.0)
                    for r in batch
                ]
                if any(
                    left["arrival_s"] > right["arrival_s"]
                    for left, right in itertools.pairwise(batch)
                ):
                    raise ValueError("unsorted arrivals")
                result.append(
                    {
                        "client": c,
                        "pool": pool,
                        "period": j,
                        "load": w["levels"][j],
                        "gamma": g,
                        "bins": "+".join(
                            str(int(b))
                            for b in sorted(
                                {quantize(r["input_tokens"], 256) for r in batch}
                            )
                        ),
                        "pairs": len(keys) * (len(keys) - 1) // 2,
                        "inversions": sum(
                            k > other
                            for i, k in enumerate(keys)
                            for other in keys[i + 1 :]
                        ),
                    }
                )
    return result


def long_rows(a):
    cases = long.customers(a)
    results = {}
    signatures = {}
    gamma = []
    v16 = type(a)(**dict(vars(a), root=study.run.teacher.ROOT))
    for c, w in cases.items():
        control = native.read(v16, c, w, "SA")
        for method, name in (("UB", "uniboost"), ("pg", study.CURRENT[PD])):
            groups, pools, sig, cfg = native.read(v16, c, w, method)
            if sig != control[2]:
                raise ValueError("changed stream")
            signatures[c] = sig
            if method == "pg":
                log = pools["prefill-0"]["phase_gate"]["subset_events"]
                for j, (b, g) in enumerate(zip(control[0], groups, strict=True)):
                    states, _ = native.old.verify_native(b, g, log, j, policy=cfg)
                    for state, block in zip(states, native.old.t.events(b)):
                        native.prev.check(state, b, block)
            else:
                gamma.extend(native.audit.gamma_rows(c, "UB", pools))
            for level in ("high", "low"):
                subset = [
                    g
                    for j, g in enumerate(groups)
                    if j >= exp.WARM and w["levels"][j] == level
                ]
                results[c, PD, name, level] = native.audit.score(subset)
    for (c, sc, m), w, job in long.jobs(a):
        _args, cell, _trace = job
        path, raw, pools = checked(*job)
        if raw["arrival_process"]["request_stream_sha256"] != signatures[c]:
            raise ValueError(("different request stream", path))
        if any(p.get("preemptions", 0) for p in pools.values()):
            raise ValueError("expected zero long stream preemptions")
        if m == "uniboost":
            gs = [
                [
                    {
                        "x": r["input_tokens"],
                        "y": r["output_tokens"],
                        "handed_off": True,
                    }
                    for r in w["rows"][j : j + exp.N]
                ]
                for j in range(0, len(w["rows"]), exp.N)
            ]
            native.audit.check_updates(
                gs, "main", "UB", pools["main"]["window_records"]
            )
            gamma.extend(native.audit.gamma_rows(c, "UB", pools))
        if m == study.CURRENT[CO]:
            replay.replay(
                replay.gates(cell["spec"], CO),
                {"0": (0.0, {"result_json": str(path)})},
                own=True,
            )
        summary = raw["scheduler_runtime"]["main" if sc == CO else "prefill-0"][
            "period_summary"
        ]
        for level in ("high", "low"):
            s = summary[level]
            periods = [
                i for i in range(exp.WARM, exp.WINDOWS) if w["levels"][i] == level
            ]
            inp = [r for i in periods for r in w["rows"][i * exp.N : (i + 1) * exp.N]]
            scale = mean(r["input_tokens"] + r["output_tokens"] for r in inp) / 250
            if (
                len(inp) != s["n"]
                or abs(
                    s["busy_s"] * s["out_tps"] - sum(r["output_tokens"] for r in inp)
                )
                > 1e-6
            ):
                raise ValueError("invalid period counters")
            s["reward"] = (
                -(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000
            )
            results[c, sc, m, level] = s
    exp.cal.write(root / "gamma.csv", gamma)
    exp.cal.write(root / "boost_order.csv", boost_order(cases, gamma))
    return [
        observation(
            "ServeGen",
            sc,
            f"SG-{c}",
            w["timestamp"],
            1,
            l,
            exp.cal.LOADS[l],
            m,
            results[c, sc, m, l]["n"],
            results[c, sc, m, l],
            0,
        )
        for c, w in cases.items()
        for sc in (PD, CO)
        for l in ("low", "high")
        for m in (*study.METHODS, study.CURRENT[sc])
    ]


def external_rows(a, start):
    blocks = study.ext.external(a, start)
    main = a.root / f"external_{start}"
    controls = a.root / "baselines" / main.name
    fresh = root / main.name
    folders = {m: controls for m in study.METHODS}
    folders.update(joint=main)
    folders[study.CURRENT[PD]] = fresh
    profiles = study.external_spec(a)
    data = {}
    mem = "configs/runtime_memory_policy_pd.json"
    for m, folder in folders.items():
        if exp.sg.sha(folder / mem) != exp.sg.sha(main / mem):
            raise ValueError("inconsistent memory policy")
        data.update(replay.ev.lanes(folder, [m]))
    logs = []
    output = []
    for ds, sc, q, load, _ in study.ext.contexts(start):
        scale = rr.grid.LOAD_SCALES[ds][load]
        current = study.CURRENT[sc]
        methods = list(study.METHODS)
        methods.append("joint" if sc == CO else current)
        reference = None
        for m in methods:
            key = ds, sc, q, load, m
            records = data[key]
            s, signature = merge(key, records)
            if reference is None:
                reference = signature
            if reference != signature or s["completed_requests"] != len(blocks[ds]):
                raise ValueError(("different input", key))
            if m == "joint":
                spec = train.config(a, sc, m)
                replay.replay(replay.gates(spec, sc), records, own=True)
            else:
                spec = profiles if m == current else rr.grid._policy_spec(m, {})
            for lane, (digest, rate, offset) in enumerate(signature):
                directory = folders[m] / f"q{q}/lane{lane}"
                with TemporaryDirectory() as tmp:
                    _, sha, meta = rr.lane_trace(
                        Path(tmp), ds, blocks[ds][lane::q], 1.0
                    )
                if (
                    sha != digest
                    or rate != scale
                    or abs(
                        offset
                        - (blocks[ds][lane]["arrival_s"] - blocks[ds][0]["arrival_s"])
                        / scale
                    )
                    > 1e-8
                ):
                    raise ValueError("external trace mismatch")
                args = rr.simulation_args(
                    directory / sc,
                    sc,
                    folders[m] / mem
                    if sc == PD
                    else rr.BENCH / "configs/qwen3-4b-k4.json",
                )
                cell = {
                    "dataset": ds,
                    "scenario": sc,
                    "policy": m,
                    "spec": spec,
                    "scale": scale,
                }
                path, raw, pools = checked(
                    args, cell, (directory / "traces" / (ds + ".csv"), sha, meta)
                )
                if path != Path(records[str(lane)][1]["result_json"]):
                    raise ValueError("path mismatch")
                events = actions = 0
                if m == current and sc == PD:
                    events, actions = replay_v16(
                        pools, spec["phase_gate"]["subset_actor"]["wait"]
                    )
                if m == "joint":
                    events = pools["main"]["phase_gate"]["events"]
                    actions = sum(
                        r["action"] != r["base_action"]
                        for r in pools["main"]["phase_gate"]["trajectory"]
                    )
                windows = sum(p.get("windows_finalized", 0) for p in pools.values())
                if m == "uniboost" and (
                    windows
                    or any(
                        p["gamma"] != 0.1 or p["window_sec"] != 10
                        for p in pools.values()
                    )
                ):
                    raise ValueError("unexpected short-window UniBoost update")
                logs.append(
                    {
                        "start": start,
                        "source": ds,
                        "scenario": sc,
                        "queues": q,
                        "load": load,
                        "method": m,
                        "lane": lane,
                        "seconds": raw["schedule_end_time_s"],
                        "windows": windows,
                        "events": events,
                        "actions": actions,
                    }
                )
            score = {
                "e2e": s["e2e_mean_s"],
                "p99": s["e2e_p99_s"],
                "ttft": s["ttft_mean_s"],
                "tpot": s["tpot_mean_s"],
                "out_tps": s["output_token_throughput_per_s"],
                "reward": s["reward"],
            }
            output.append(
                observation(
                    "External",
                    sc,
                    ds,
                    start,
                    q,
                    load,
                    scale,
                    current if m == "joint" else m,
                    s["completed_requests"],
                    score,
                    s["preemptions"],
                )
            )
    return output, logs


def warm_rows(a):
    rows, updates = [], []
    signatures = {}
    for (ds, load, method), prefix, block, job in warm.jobs(a):
        path, raw, pools = checked(*job)
        sig = raw["arrival_process"]["request_stream_sha256"]
        if signatures.setdefault((ds, load), sig) != sig:
            raise ValueError("different warm streams")
        if method == "uniboost":
            groups = [
                [
                    {
                        "x": r["input_tokens"],
                        "y": r["output_tokens"],
                        "handed_off": r["output_tokens"] > 1,
                    }
                ]
                for r in prefix
            ] + [[]]
            for pool, p in pools.items():
                windows = p["window_records"]
                native.audit.check_updates(groups, pool, "UB", windows)
                if (
                    p["windows_finalized"] != warm.WARM
                    or p["window_sec"] != 10
                    or any(
                        w["window"] != i or w["t"] != 10 * (i + 1)
                        for i, w in enumerate(windows)
                    )
                    or len(windows) != warm.WARM
                    or p["gamma"] != windows[-1]["gamma"]
                    or p["gamma"] == 0.1
                ):
                    raise ValueError("incomplete warm-up")
                updates.extend(
                    {
                        "source": ds,
                        "load": load,
                        "pool": pool,
                        "window": w["window"],
                        "samples": w["samples"],
                        "gamma": w["gamma"],
                    }
                    for w in windows
                )
        else:
            replay_v16(pools, job[1]["spec"]["phase_gate"]["subset_actor"]["wait"])
        s = raw["scheduler_runtime"]["prefill-0"]["period_summary"]["test"]
        scale = mean(r["input_tokens"] + r["output_tokens"] for r in block) / 250
        preempt = sum(p.get("preemptions", 0) for p in pools.values())
        if preempt or s["n"] != len(block):
            raise ValueError(("preemption or missing samples", path))
        s["reward"] = (
            -(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000
        )
        rows.append(
            observation(
                "Warm",
                PD,
                ds,
                warm.OFFSET,
                1,
                load,
                rr.grid.LOAD_SCALES[ds][load],
                method,
                s["n"],
                s,
                preempt,
            )
        )
    exp.cal.write(study.ROOT / "warm_gamma.csv", updates)
    return rows


def pair_rows(cells):
    groups = defaultdict(dict)
    for r in cells:
        key = tuple(r[k] for k in KEY)
        if r["method"] in groups[key]:
            raise ValueError(("duplicate result", key))
        groups[key][r["method"]] = r
    pairs = []
    for key, methods in groups.items():
        suite, sc = key[:2]
        current = study.CURRENT[sc]
        baselines = ["UniBoost"] if suite == "Warm" else ["UniBoost", "FCFS", "SJF"]
        if (
            set(methods) != {current, *baselines}
            or len({(v["n"], v["scale"]) for v in methods.values()}) != 1
        ):
            raise ValueError(("incomplete or unpaired results", key))
        candidate = methods[current]
        for m in baselines:
            ref = methods[m]
            changes = {k + "_pct": 100 * (candidate[k] / ref[k] - 1) for k in METRICS}
            delta = candidate["reward"] - ref["reward"]
            pairs.append(
                dict(
                    zip(KEY, key),
                    method=current,
                    baseline=m,
                    **changes,
                    delta_reward=delta,
                    breach=int(
                        changes["p99_ms_pct"] > 1 + 1e-9
                        or changes["out_tps_pct"] < -1 - 1e-9
                    ),
                )
            )
    return pairs


def aggregate(rows, paired=False):
    groups = defaultdict(list)
    for row in rows:
        q = "Q" + str(row["queues"])
        l = row["load"]
        ds = row["source"]
        details = ["all", l, ds, ds + "/" + l]
        if row["suite"] == "External":
            details.extend([q, q + "/" + l, ds + "/" + q, ds + "/" + q + "/" + l])
        for group in details:
            groups[
                row["suite"], row["scenario"], group, row["method"], row.get("baseline")
            ].append(row)
    fields = (
        ([k + "_pct" for k in METRICS] + ["delta_reward"])
        if paired
        else [*METRICS, "reward"]
    )
    output = []
    for (suite, sc, group, m, b), items in groups.items():
        summary = {"suite": suite, "scenario": sc, "group": group, "method": m}
        if paired:
            summary.update(baseline=b)
        summary.update(
            count=len(items), **{k: mean(r[k] for r in items) for k in fields}
        )
        if paired:
            wins = sum(r["delta_reward"] > 1e-8 for r in items)
            losses = sum(r["delta_reward"] < -1e-8 for r in items)
            summary.update(
                wins=wins,
                ties=len(items) - wins - losses,
                losses=losses,
                breaches=sum(r["breach"] for r in items),
            )
        output.append(summary)
    return output


def collect(a):
    study.freeze(a)
    cells = long_rows(a)
    logs = []
    for start in train.STARTS:
        rows, lanes = external_rows(a, start)
        cells.extend(rows)
        logs.extend(lanes)
    cells.extend(warm_rows(a))
    pairs = pair_rows(cells)
    if (len(cells), len(pairs), len(logs)) != (268, 198, 288):
        raise ValueError("missing comparisons")
    if any(r["preemptions"] for r in cells):
        raise ValueError("preemptions detected")
    study.freeze(a)
    return {
        "cells": cells,
        "paired": pairs,
        "means": aggregate(cells),
        "summary": aggregate(pairs, True),
        "external_audit": logs,
    }


if __name__ == "__main__":
    results = collect(train.options())
    for label, output in results.items():
        exp.cal.write(root / (label + ".csv"), output)
        print(label, len(output))
