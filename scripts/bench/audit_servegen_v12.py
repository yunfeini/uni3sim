"""Check native launches, path accounting, gamma and burst boundaries."""

import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import servegen_v12 as exp
from pd_times import STAGES

METRICS = ("e2e", "p99", "out_tps", "ttft", "tpot")
rr = exp.rr


def read(root, ds, m, rows, spec, *, continuous=False):
    args = rr.simulation_args(
        root / exp.PD, exp.PD, root / "configs/runtime_memory_policy_pd.json"
    )
    cfg, policy = rr.grid._policy_config_and_policy(args, spec)
    folder = root / exp.PD / ds
    stem = ds + "_s1_" + m
    path = folder / "results" / (stem + ".json")
    trace = root / "traces" / (ds + ".csv")
    with TemporaryDirectory() as tmp:
        digest = rr.grid._write_trace(Path(tmp) / "input.csv", rows)
    argv = rr.grid._runner_argv(
        args, trace, digest, 1.0, policy, cfg, path.with_name("." + stem + ".tmp.json")
    )
    with (folder / "logs" / (stem + ".log")).open() as stream:
        if stream.readline().strip() != " ".join(argv) or digest != exp.sg.sha(trace):
            raise ValueError(f"launch mismatch {stem}")
    raw = json.loads(path.read_text())
    pools = rr.grid.policy_stats_by_pool(raw)
    if set(pools) != {"prefill-0", "decode-0"} or any(
        p["policy"] != policy or p["last_error"] or p["preemptions"]
        for p in pools.values()
    ):
        raise ValueError(f"wrong deployment, policy error or nonzero preemption {stem}")
    if raw["arrival_process"]["request_count"] != len(rows) or raw[
        "scheduler_progress"
    ]["summary"]["completed_requests"] != len(rows):
        raise ValueError("incomplete episode")
    if "phase_gate" in spec:
        gate = spec["phase_gate"]
        for pool, action in [
            ("prefill-0", gate["mode"] == "phase"),
            ("decode-0", gate["cross_pool"]["d_shortest"]),
        ]:
            g = pools[pool]["phase_gate"]
            rank_cfg = gate.get("decode_event", {})
            neural = pool == "decode-0" and rank_cfg.get("model", {}).get("kind") == "neural_rank"
            if rank_cfg.get("model", {}).get("kind") == "dual_rank":
                from src.serving.schedule.policy import neural_rank
                rank_cfg = neural_rank.role_config(rank_cfg, pool.split("-")[0])
                neural = True
            rng = None
            if neural:
                from src.serving.schedule.policy import neural_rank
                rng = neural_rank.generator(rank_cfg)

            def expected(event, pool=pool, action=action, neural=neural, rank_cfg=rank_cfg, rng=rng):
                if neural:
                    budget = None
                    if pool == "prefill-0" and rng is None:
                        budget = int(argv[argv.index("--max-batched-tokens") + 1])
                    return neural_rank.verify(event, rank_cfg, rng, prefill_budget=budget)
                if pool == "decode-0" and "decode_event" in gate:
                    from src.serving.schedule.policy.decode_event import choose
                    return int(choose(event["obs"], gate["decode_event"]))
                if pool == "decode-0" and "joint_event" in gate:
                    if event["order_mode"] not in ("A", "S", "R"):
                        raise ValueError("invalid decode mode")
                    return int(event["order_mode"] != "A")
                return int(action)

            if (
                g["mode"] != ("phase" if action else "arrival")
                or g["events"] != len(g["trajectory"])
                or any(e["action"] != expected(e) for e in g["trajectory"])
                or (gate["freeze_estimator"] and g["updates"])
            ):
                raise ValueError("unexpected phase behavior")
    recorded = pools["prefill-0"]["pd_paths"]
    paths = {p["request_id"]: p for p in recorded}
    if len(paths) != len(rows) or len(paths) != len(recorded):
        raise ValueError("duplicate or missing request")
    groups = []
    for i, r in enumerate(rows):
        p = paths[r["request_id"]]
        j = 0 if continuous else i // exp.N
        if i == 0 or not continuous and i % exp.N == 0:
            groups.append([])
        if (
            abs(r["arrival_s"] - p["arrival"]) > 1e-8
            or p["arrival"] < j * exp.PERIOD
            or (not continuous and p["finish"] >= (j + 1) * exp.PERIOD)
            or p["handed_off"] != (r["output_tokens"] > 1)
            or abs(sum(p[s] for s in STAGES) - p["e2e"]) > 1e-8
            or abs(p["finish"] - p["arrival"] - p["e2e"]) > 1e-8
        ):
            raise ValueError(f"invalid or overlapping bursts {stem} {j}")
        groups[-1].append({**p, "x": r["input_tokens"], "y": r["output_tokens"]})
    return groups, pools, raw["arrival_process"]["request_stream_sha256"]


def check_updates(groups, role, method, windows):
    """Recover native service samples from the drained request cohorts."""
    gamma = 0.1
    history = []
    for group, w in zip(groups[:-1], windows, strict=True):
        samples = [
            (p["x"] + (1 if role == "prefill-0" else p["y"])) / 250
            for p in group
            if role == "prefill-0" or p["handed_off"]
        ]
        if len(samples) != w["samples"]:
            raise ValueError("incorrect completion count")
        history.append(samples)
        values = [v for batch in history[-12:] for v in batch]
        if len(values) >= 2 and method == "UB":
            lo, hi = np.quantile(values, [0.95, 0.99])
            gamma = np.clip(
                0.8 * gamma + 0.2 * np.log(5) / max(hi - lo, 1e-9), 1e-5, 10.0
            )
        if abs(gamma - w["gamma"]) > 1e-9:
            raise ValueError("unreproducible UniBoost update")


def gamma_rows(c, method, pools, *, continuous=False):
    output = []
    for pool, stats in pools.items():
        records = stats["window_records"]
        if (
            len(records) < exp.WINDOWS - 1
            or (not continuous and len(records) != exp.WINDOWS - 1)
            or stats["windows_finalized"] != len(records)
            or stats["window_sec"] != exp.PERIOD
        ):
            raise ValueError("missing full windows")
        last = 0.1
        for j, w in enumerate(records):
            n = sum(v["samples"] for v in records[max(0, j - 11) : j + 1])
            if (
                w["gamma_samples"] != n
                or w["window"] != j
                or w["t"] != (j + 1) * exp.PERIOD
            ):
                raise ValueError("wrong lookback")
            g = w["gamma"]
            if not 1e-5 <= g <= 10 or (method == "U0" and g != 0.1):
                raise ValueError("gamma control drift")
            output.append(
                {
                    "client": c,
                    "method": method,
                    "pool": pool,
                    "window": j,
                    "t": w["t"],
                    "samples": w["samples"],
                    "pooled": n,
                    "eligible": int(n >= 2),
                    "gamma": g,
                    "changed": int(abs(g - last) > 1e-10),
                }
            )
            last = g
        if last != stats["gamma"] or (
            method == "UB" and all(w["gamma"] == 0.1 for w in records)
        ):
            raise ValueError("unexpected gamma series")
    return output


def score(groups):
    """Pool request percentiles, exclude the designed idle gaps from active TPS."""
    paths = [p for group in groups for p in group]
    busy = sum(
        max(p["finish"] for p in g) - min(p["arrival"] for p in g) for g in groups
    )
    tokens = sum(p["y"] for p in paths)
    scale = mean(p["x"] + p["y"] for p in paths) / 250.0
    latency = mean(p["e2e"] for p in paths)
    tail = float(np.percentile([p["e2e"] for p in paths], 99))
    tps = tokens / busy
    tpots = [p["tpot"] for p in paths if p["tpot"] is not None]
    return dict(
        reward=-(3 * latency + 0.5 * tail) / scale + 0.5 * tps / 1000,
        e2e=latency,
        p99=tail,
        out_tps=tps,
        ttft=mean(p["ttft"] for p in paths),
        tpot=mean(tpots) if tpots else None,
        wall_tps=tokens / (exp.PERIOD * len(groups)),
        blocked=sum(p["kv_wait"] > 1e-9 for p in paths),
        n=len(paths),
        busy_s=busy,
        **{s: mean(p[s] for p in paths) for s in STAGES},
    )


def audit(a, data, methods, *, save=True):
    import sys

    sys.path.insert(0, str(rr.ROOT))
    from src.serving.schedule.policy.keys import quantize

    cells = []
    series = []
    bursts = []
    changes = []
    for c, w in data.items():
        ds = f"sg_v12_{c}"
        signatures = set()
        controls = {}
        for m in methods + (("U0",) if w["split"] == "validation" else ()):
            groups, pools, signature = read(a.root, ds, m, w["rows"], exp.config(a, m))
            signatures.add(signature)
            if m in ("UB", "U0"):
                controls[m] = groups
                series.extend(gamma_rows(c, m, pools))
                for role, p in pools.items():
                    check_updates(groups, role, m, p["window_records"])
            meta = {"client": c, "split": w["split"], "method": m}
            for j, g in enumerate(groups):
                bursts.append(
                    dict(
                        **meta,
                        window=j,
                        load=w["levels"][j],
                        warm=int(j < exp.WARM),
                        **score([g]),
                    )
                )
            for level in exp.cal.LOADS:
                selected = [
                    g
                    for j, g in enumerate(groups)
                    if j >= exp.WARM and w["levels"][j] == level
                ]
                if len(selected) != 6:
                    raise ValueError("unbalanced loads")
                cells.append(dict(**meta, load=level, **score(selected)))
        if len(signatures) != 1:
            raise ValueError("stream mismatch")
        if "U0" in controls:
            for j in range(exp.WARM, exp.WINDOWS):
                live, frozen = controls["UB"][j], controls["U0"][j]
                delta = {
                    k: sum(
                        abs(p[k] - q[k]) > 1e-8
                        for p, q in zip(live, frozen, strict=True)
                    )
                    for k in ("p_start", "p_end", "handoff", "finish")
                }
                changes.append(
                    dict(
                        client=c,
                        window=j,
                        load=w["levels"][j],
                        bins=len({quantize(p["x"], 256.0) for p in live}),
                        **delta,
                    )
                )
    for name, rows in (
        ("gamma", series),
        ("bursts", bursts),
        ("cells", cells),
        ("gamma_effects", changes),
    ):
        if save and rows:
            exp.cal.write(a.root / f"{name}.csv", rows)
    return cells
