"""Compare frozen V10 with native baselines, V6 and a fixed phase rule."""

import json
from collections import defaultdict
from pathlib import Path

import baselines_servegen_v10 as bench
import external_servegen_v10 as ext
import numpy as np
import report_servegen_v10 as report
import train_servegen_v10 as train
from compare_replicas import merge

METHODS = ("joint", *bench.BASELINES, *bench.ABLATIONS)
METRICS = ("e2e_mean_s", "e2e_p99_s", report.TPS)
EPS = 1e-8


def check_run(a, folder, key, records, signature):
    ds, sc, q, _, method = key
    rr = ext.phase.rr
    spec = (
        bench.base_config(a, sc, method)
        if method in bench.ABLATIONS
        else rr.grid._policy_spec(method, {})
    )
    row, sig = merge(key, records)
    if sig != signature or row["completed_requests"] != ext.phase.BLOCK:
        raise ValueError(f"unpaired run: {key}")
    memory = (
        folder / "configs/runtime_memory_policy_pd.json"
        if sc == "pd_disagg"
        else rr.BENCH / "configs/qwen3-4b-k4.json"
    )
    for i, (digest, rate, _) in enumerate(sig):
        root = folder / f"q{q}/lane{i}"
        trace = root / "traces" / (ds + ".csv")
        args = rr.simulation_args(root / sc, sc, memory)
        config, policy = rr.grid._policy_config_and_policy(args, spec)
        result = root / sc / ds / "results" / f"{ds}_s{rate:g}_{method}.json"
        rec = records[str(i)][1]
        cmd = rr.grid._runner_argv(
            args,
            trace,
            digest,
            rate,
            policy,
            config,
            result.with_name(f".{result.stem}.tmp.json"),
        )
        with open(rec["log"]) as log:
            if (
                Path(rec["result_json"]) != result
                or ext.sg.sha(trace) != digest
                or log.readline().strip() != " ".join(cmd)
            ):
                raise ValueError(f"config mismatch: {result}")
        pools = rr.grid.policy_stats_by_pool(json.loads(result.read_text()))
        if len(pools) != (2 if sc == "pd_disagg" else 1) or any(
            p["policy"] != policy
            or (method in ("sjf", "srpt") and p["predictor_mode"] != "online_causal")
            for p in pools.values()
        ):
            raise ValueError(f"unexpected controller: {key}")
    return row


def load_window(a, start):
    # Rebuild V10 input traces from pinned test data and replay greedy actions.
    original, _ = report.verify(a, start)
    original = {
        (r["dataset"], r["scenario"], r["queues"], r["load"]): r
        for r in original
        if r["policy"] == "joint"
    }
    root = a.root / "baselines"
    main = a.root / f"external_{start}"
    standard = root / main.name
    folders = {m: standard for m in bench.BASELINES}
    folders.update(
        {m: root / f"{prefix}_{start}" for m, prefix in bench.ABLATIONS.items()}
    )
    memory = "configs/runtime_memory_policy_pd.json"
    for folder in set(folders.values()):
        if ext.sg.sha(folder / memory) != ext.sg.sha(main / memory):
            raise ValueError("PD memory settings differ")
    lanes = bench.ev.ev.lanes
    joint = lanes(main, ["joint"])
    runs = lanes(standard, bench.BASELINES)
    expected = {(*k, m) for k in original for m in bench.BASELINES}
    for m in bench.ABLATIONS:
        runs.update(lanes(folders[m], [m]))
        expected.update((*k[:4], m) for k in bench.changed(a, start, m))
    if set(runs) != expected:
        raise ValueError("incomplete baseline grid")
    rows = []
    for k, reference in sorted(original.items()):
        key = (*k, "joint")
        _, signature = merge(key, joint[key])
        rows.append({**reference, "trajectory_source": "joint"})
        for m in METHODS[1:]:
            key = (*k, m)
            if m in bench.ABLATIONS and key not in runs:
                rows.append({**reference, "policy": m, "trajectory_source": "joint"})
                continue
            row = check_run(a, folders[m], key, runs[key], signature)
            rows.append({"start": start, **row, "trajectory_source": m})
    return rows


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        ds, sc = row["dataset"], row["scenario"]
        for source in (
            "all",
            ds,
            *(("burstgpt",) if ds.startswith("burstgpt") else ()),
        ):
            for deployment in ("all", sc):
                groups[source, deployment, row["policy"]].append(row)
    for (name, sc, method), group in sorted(groups.items()):
        yield {
            "dataset": name,
            "scenario": sc,
            "policy": method,
            "n": len(group),
            "preemptions": int(sum(r["preemptions"] for r in group)),
            **{
                k: np.mean([r[k] for r in group if r[k] is not None])
                for k in ("reward", *report.METRICS, report.TPS)
            },
        }


def compare(rows):
    # Count dominated rows and practical gains separately from reward wins.
    paired = defaultdict(dict)
    for r in rows:
        key = (r["dataset"], r["start"], r["scenario"], r["queues"], r["load"])
        if r["policy"] in paired[key]:
            raise ValueError("duplicate entry")
        paired[key][r["policy"]] = r
    for key, policies in sorted(paired.items()):
        if set(policies) != set(METHODS):
            raise ValueError("incomplete comparison")
        v10 = policies["joint"]
        for name in METHODS[1:]:
            other = policies[name]
            diff = np.array([100 * (v10[k] / other[k] - 1) for k in METRICS])
            gains = diff * [-1, -1, 1]
            if not np.isfinite(gains).all():
                raise ValueError("invalid metric")
            yield {
                **dict(
                    zip(
                        ("dataset", "start", "scenario", "queues", "load"),
                        key,
                        strict=True,
                    )
                ),
                "reference": name,
                "delta_reward": v10["reward"] - other["reward"],
                **{k + "_pct": v for k, v in zip(METRICS, diff, strict=True)},
                "pareto_win": int(min(gains) >= -EPS and max(gains) > EPS),
                "pareto_loss": int(max(gains) <= EPS and min(gains) < -EPS),
                "outcome_1pct": outcome(gains, 1),
                "v10_overrode_base": int(
                    policies["split_ppo"]["trajectory_source"] != "joint"
                ),
            }


def outcome(gains, tolerance):
    """Positive values are improvements. Report trades instead of netting them."""
    better, worse = max(gains) > tolerance, min(gains) < -tolerance
    if better and worse:
        return "tradeoff"
    if better:
        return "win"
    if worse:
        return "loss"
    return "tie"


def sensitivity(pairs):
    groups = defaultdict(list)
    for row in pairs:
        for sc in ("all", row["scenario"]):
            for ds in (
                "all",
                "azure" if row["dataset"] == "azure_full" else "burstgpt",
            ):
                groups[row["reference"], sc, ds].append(row)
    for (ref, sc, source), group in sorted(groups.items()):
        gains = np.array([[r[k + "_pct"] for k in METRICS] for r in group]) * [
            -1,
            -1,
            1,
        ]
        for threshold in (0.5, 1.0, 2.0):
            results = [outcome(g, threshold) for g in gains]
            yield {
                "reference": ref,
                "scenario": sc,
                "dataset": source,
                "n": len(group),
                "tolerance_pct": threshold,
                **{
                    key: results.count(key)
                    for key in ("win", "tie", "loss", "tradeoff")
                },
                **{
                    k + "_median_pct": np.median([r[k + "_pct"] for r in group])
                    for k in METRICS
                },
            }


def save(root, rows):
    effects = report.summarize(rows, METHODS)
    comparisons = list(compare(rows))
    for f, data in (
        ("comparison", rows),
        ("effects", effects),
        ("summary", list(summaries(rows))),
        ("paired", comparisons),
        ("sensitivity", list(sensitivity(comparisons))),
    ):
        ext.cal.write(root / f"{f}.csv", data)
    fields = (
        "dataset",
        "start",
        "scenario",
        "queues",
        "load",
        "policy",
        "reward",
        *METRICS,
        "ttft_mean_s",
        "tpot_mean_s",
    )
    payload = [{k: r[k] for k in fields} for r in rows]
    template = Path(__file__).with_name("servegen_v10_baselines.html").read_text()
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (root / "comparison.html").write_text(template.replace("__ROWS__", raw))
    for r in effects:
        if (r["dataset"], r["queues"], r["load"], r["start"]) == ("all", 0, "all", -1):
            print(
                r["reference"],
                r["scenario"],
                r["wins"],
                r["ties"],
                r["losses"],
                *(
                    round(r[k], 5)
                    for k in ("delta_reward", *(s + "_pct" for s in METRICS))
                ),
            )


if __name__ == "__main__":
    args = train.options()
    data = [r for start in train.STARTS for r in load_window(args, start)]
    train.lock(args)
    save(args.root / "baselines", data)
