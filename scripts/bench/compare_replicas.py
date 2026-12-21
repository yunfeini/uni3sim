"""Pool native per-lane request CDFs and compare methods on identical inputs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from collect_phase_metrics import phase_metrics_from_payload
from collect_policy_episodes import policy_stats_by_pool, reward_from_payload


def expand_cdf(dist):
    n = dist["eligible_request_count"]
    cdf = dist["empirical_cdf"]
    counts = np.rint(n * np.array(cdf["cumulative_probabilities"])).astype(int)
    values = np.repeat(cdf["values_s"], np.diff(counts, prepend=0))
    if len(values) != n or not np.isfinite(values).all():
        raise ValueError("invalid lane CDF")
    return values


def pool_distribution(samples):
    values = np.sort(np.concatenate(samples))
    if not len(values):
        return {"availability": "unavailable_no_eligible_requests"}
    return dict(availability="available",
                quantiles=dict(percentiles=[50, 99], values_s=np.percentile(values, [50, 99])),
                empirical_cdf=dict(values_s=values,
                                   cumulative_probabilities=np.arange(1, len(values)+1) / len(values)))


def merge(key, lanes):
    dataset, scenario, q, load, policy = key
    if set(map(int, lanes)) != set(range(q)):
        raise ValueError(f"incomplete lanes for {key}")
    fields = ("prefill_tokens", "decode_tokens", "mixed_steps", "prefill_active_s",
              "decode_active_s", "preemptions_total", "completed")
    totals = Counter()
    hist = defaultdict(list)
    choices = Counter()
    inputs = outputs = requests = guarded = 0
    end = 0.
    signature = []
    for lane in range(q):
        delay, rec = lanes[str(lane)]
        payload = json.loads(Path(rec["result_json"]).read_text())
        source = payload["request_source"]["trace"]
        scale = payload["arrival_process"]["arrival_rate_scale"]
        stats = source["statistics"]
        phase = phase_metrics_from_payload(payload)
        if (rec["status"] not in ("ok", "cached") or rec["requests"] != phase["completed"]
                or rec["dataset"] != dataset or rec["scenario"] != scenario or rec["load"] != load
                or abs(scale - rec["arrival_rate_scale"]) > 5.1e-7
                or rec["requests"] != stats["request_count"] or rec["policy"] != policy
                or any(v.get("last_error") for v in policy_stats_by_pool(payload).values())):
            raise ValueError(f"failed or mismatched run: {key}")
        signature.append((source["source_sha256"], scale, delay))
        totals.update({name: phase[name] for name in fields})
        for s in policy_stats_by_pool(payload).values():
            choices.update(s.get("expert_gate", {}).get("counts", {}))
            choices.update(s.get("phase_gate", {}).get("counts", {}))
            guarded += s.get("expert_gate", {}).get("guarded", 0)
            guarded += s.get("phase_gate", {}).get("guarded", 0)
        for metric in ("latency_s", "ttft_s", "tpot_s"):
            hist[metric].append(expand_cdf(payload["metrics"]["latency_distributions"][metric]))
        end = max(end, delay + payload["schedule_end_time_s"])
        requests += stats["request_count"]
        inputs += stats["input_tokens_total"]
        outputs += stats["output_tokens_total"]
    if sum(map(len, hist["latency_s"])) != requests:
        raise ValueError("missing latencies")
    combined = {
        "metrics": dict(latency_distributions={k: pool_distribution(v) for k, v in hist.items()},
                        request_throughput_per_s=requests / end,
                        output_token_throughput_per_s=outputs / end),
        "scheduler_progress": {"summary": {"completed_requests": requests}},
        "scheduler_runtime": {"main": {"scheduling_policy": {
            "preemptions": totals["preemptions_total"]}}}}
    reward, _, metrics = reward_from_payload(
        combined, requests=requests, k=4*q, rate=250.,
        service_scale_s=(inputs + outputs) / (requests * 250.))
    if q == 1 and abs(reward - lanes["0"][1]["reward"]) > 1e-8:
        raise ValueError("single-lane reward drift")
    row = dict(dataset=dataset, scenario=scenario, queues=q, load=load,
               scale=rec["scale"], policy=policy, reward=reward, **metrics,
               **{name: totals[name] for name in fields[:-2]},
               decisions=sum(choices.values()), guarded=guarded,
               choices=json.dumps(choices, sort_keys=True))
    del row["windows_finalized"]
    return row, signature


def compare(dirs, dataset=None):
    groups = defaultdict(dict)
    signatures = {}
    policies = set()
    for root in dirs:
        with (root / "lanes.jsonl").open() as stream:
            for line in stream:
                obj = json.loads(line)
                key = tuple(obj["key"])
                if dataset and key[0] != dataset:
                    continue
                row, signature = merge(key, obj["lanes"])
                ctx, name = key[:-1], key[-1]
                if signatures.setdefault(ctx, signature) != signature or name in groups[ctx]:
                    raise ValueError(f"unpaired or duplicate runs: {key}")
                policies.add(name)
                groups[ctx][name] = row
    if not groups or "v19" not in policies:
        raise ValueError("missing comparison or V19")
    rows = []
    for ctx, members in sorted(groups.items()):
        if set(members) != policies:
            raise ValueError(f"unmatched policies: {ctx}")
        best = max(row["reward"] for row in members.values())
        for name, row in sorted(members.items()):
            row["regret"] = best - row["reward"]
            for baseline in ("fcfs", "v19", "bc"):
                if baseline in members:
                    ref = members[baseline]
                    row["delta_reward_" + baseline] = row["reward"] - ref["reward"]
                    for field in ("e2e_mean_s", "e2e_p99_s", "ttft_mean_s", "tpot_mean_s"):
                        if row[field] is not None and ref[field]:
                            row[field + "_pct_" + baseline] = 100 * (row[field] / ref[field] - 1)
                        else:
                            row[field + "_pct_" + baseline] = None
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--dataset", help="restrict all directories to a single common dataset")
    args = p.parse_args()
    rows = compare(args.directories, args.dataset)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in sorted({row["policy"] for row in rows}):
        selected = [row for row in rows if row["policy"] == name]
        deltas = np.array([row["delta_reward_v19"] for row in selected])
        print(name, len(selected), "W/T/L vs v19", (deltas > 1e-8).sum(),
              (abs(deltas) <= 1e-8).sum(), (deltas < -1e-8).sum(),
              "mean reward delta", deltas.mean(), "mean regret",
              np.mean([r["regret"] for r in selected]))


if __name__ == "__main__":
    main()
