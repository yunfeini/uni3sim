"""Check paired traces and report effect sizes and gate behavior for each intervention."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from compare_replicas import compare
import run_phase_study as study

sys.path.insert(0, str(study.rr.ROOT / "src/serving/schedule/policy"))
from phase_gate import PhaseGate

METRICS = ("e2e_mean_s", "e2e_p99_s", "ttft_mean_s", "ttft_p99_s",
           "tpot_mean_s", "tpot_p99_s", "request_throughput_per_s")
PAIRS = (("prompt", "fcfs"), ("phase", "prompt"), ("bc2", "phase"),
         ("bc2", "bc2_window"), ("ppo2", "bc2"), ("ppo2", "v19"),
         ("ppo2", "uniboost"), ("ppo2", "phase"))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def contrasts(rows, comparisons=PAIRS):
    grouped = defaultdict(dict)
    for r in rows:
        key = (r["scenario"], r["dataset"], r["queues"], r["load"])
        grouped[key][r["policy"]] = r
    output = []
    for name, reference in comparisons:
        for scenario in ("all", *study.rr.grid.DEFAULT_SCENARIOS):
            pairs = [(v[name], v[reference]) for k, v in grouped.items()
                     if scenario == "all" or k[0] == scenario]
            if not pairs:
                continue
            delta = np.array([a["reward"]-b["reward"] for a, b in pairs])
            row = dict(policy=name, reference=reference, scenario=scenario, n=len(pairs),
                       wins=int((delta > 1e-8).sum()), ties=int((abs(delta) <= 1e-8).sum()),
                       losses=int((delta < -1e-8).sum()), delta_reward=delta.mean())
            for col in METRICS:
                values = [100*(a[col]/b[col]-1) for a, b in pairs
                          if a[col] is not None and b[col]]
                row[col + "_pct"] = np.mean(values) if values else None
            output.append(row)
    return output


def by_load(rows):
    output = []
    for q, load in sorted({(r["queues"], r["load"]) for r in rows}):
        subset = [r for r in rows if (r["queues"], r["load"]) == (q, load)]
        output.extend(dict(queues=q, load=load, **effect) for effect in contrasts(subset))
    return output


def deployment_rule(rows):
    # Frozen after the main screen. Reuse exact trajectories selected by role only.
    rule = {"colocated": "prompt", "pd_disagg": "phase"}
    return [dict(r, policy="by_deployment") for r in rows if r["policy"] == rule[r["scenario"]]]


def training_actions(root):
    """Compare checkpoints on the same visited states, without reusing returns."""
    rows = []
    for stage in ("round1", "round2"):
        traces = defaultdict(list)
        for line in (root / stage / "lanes.jsonl").read_text().splitlines():
            data = json.loads(line)
            path = Path(data["lanes"]["0"][1]["result_json"])
            pools = study.rr.grid.policy_stats_by_pool(json.loads(path.read_text()))
            for stats in pools.values():
                g = stats["phase_gate"]
                traces[g["role"]].append(g["trajectory"])
        for policy in ("bc2", "ppo1", "ppo2"):
            # Only policy(x) runs here. The simulator has already computed x.
            prior = root / stage / "configs" / (study.SOURCES[0] + ".json")
            cfg = study.config(policy, prior, root / (policy + ".npz"))["phase_gate"]
            for role, trajectories in sorted(traces.items()):
                actor = PhaseGate(cfg, role)
                probabilities = []
                switches = 0
                for trajectory in trajectories:
                    actions = []
                    for step in trajectory:
                        action, logp = actor.policy(step["x"])
                        actions.append(action)
                        probabilities.append(np.exp(logp) if action else 1 - np.exp(logp))
                    switches += sum(a != b for a, b in zip(actions, actions[1:]))
                if probabilities:
                    rows.append(dict(stage=stage, policy=policy, role=role,
                                     decisions=len(probabilities), switches=switches,
                                     shortest=sum(int(p > .5) for p in probabilities),
                                     p_min=min(probabilities), p_max=max(probabilities)))
    return rows


def diagnostics(roots):
    output = []
    for root in roots:
        for line in (root / "lanes.jsonl").read_text().splitlines():
            data = json.loads(line)
            ds, scenario, q, load, policy = data["key"]
            if policy in study.BASELINES:
                continue
            for lane, (_, rec) in data["lanes"].items():
                payload = json.loads(Path(rec["result_json"]).read_text())
                pools = study.rr.grid.policy_stats_by_pool(payload)
                expected = {"colocated"} if scenario == "colocated" else {"prefill", "decode"}
                if {v["phase_gate"]["role"] for v in pools.values()} != expected:
                    raise ValueError("phase mismatch")
                for stats in pools.values():
                    g = stats["phase_gate"]
                    decisions = sum(g["counts"].values())
                    if (decisions != len(g["trajectory"]) or
                            g["clock"] == "event" and decisions != g["events"]
                            or g["role"] == "prefill" and g["updates"] != 0):
                        raise ValueError("inconsistent phase diagnostics")
                    acts = [s["action"] for s in g["trajectory"]]
                    output.append(dict(dataset=ds, scenario=scenario, queues=q,
                                       load=load, policy=policy, lane=lane, role=g["role"],
                                       events=g["events"], opportunities=g["opportunities"],
                                       decisions=decisions, shortest=g["counts"]["shortest"],
                                       one_slot=sum(s["free"] == 1 for s in g["trajectory"]),
                                       reorders=g["reorders"], updates=g["updates"],
                                       guarded=g.get("guarded", 0),
                                       switches=sum(a != b for a, b in zip(acts, acts[1:])),
                                       windows=stats["windows_finalized"]))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    root = p.parse_args().root
    paths = [root / k for k in ("reference", "fixed", "imitation", "ppo")]
    rows = compare(paths)
    expected = {(ds, scenario, q, level, method)
                for ds, scenario, q, level, _ in study.plan("test")
                for method in (*study.BASELINES, "prompt", "phase", "bc2", "bc2_window", "ppo2")}
    actual = {(r["dataset"], r["scenario"], r["queues"], r["load"], r["policy"]) for r in rows}
    if actual != expected or any(r["completed_requests"] != study.BLOCK for r in rows):
        raise ValueError("incomplete phase evaluation")
    effects = contrasts(rows)
    stats = diagnostics(paths)
    write(root / "comparison.csv", rows)
    write(root / "effects.csv", effects)
    write(root / "by_load.csv", by_load(rows))
    write(root / "decisions.csv", stats)
    write(root / "training_actions.csv", training_actions(root))
    for r in effects:
        if r["scenario"] == "all":
            print(r["policy"], "vs", r["reference"], r["wins"], r["ties"], r["losses"],
                  "reward delta %+.6f, mean %+.3f%%, p99 %+.3f%%" %
                  (r["delta_reward"], r["e2e_mean_s_pct"], r["e2e_p99_s_pct"]))
    extra = root / "followup"
    more = [extra, root / "validation", root / "early"]
    if all((p / "lanes.jsonl").is_file() for p in more):
        followup = compare(more)
        methods = ("ppo2", "ppo2_window", "ppo2_guard", "v19", "uniboost", "prompt", "phase",
                   "bc2", "ppo1", "ppo1_window")
        keys = {(ds, scenario, q, level, method)
                for ds, scenario, q, level, _ in study.plan("followup") for method in methods}
        if keys != {(r["dataset"], r["scenario"], r["queues"], r["load"], r["policy"])
                    for r in followup} or any(r["completed_requests"] != study.BLOCK for r in followup):
            raise ValueError("incomplete confidence evaluation")
        extra_effects = contrasts(followup + deployment_rule(followup), (
            ("ppo1", "ppo1_window"), ("ppo1", "bc2"), ("ppo1", "ppo2"),
            ("ppo1", "v19"), ("ppo1", "uniboost"),
            ("phase", "prompt"), ("bc2", "phase"), ("ppo2", "bc2"),
            ("ppo2_guard", "ppo2"), ("ppo2", "ppo2_window"), ("ppo2", "v19"),
            ("ppo2", "uniboost"), ("by_deployment", "ppo2"), ("by_deployment", "prompt"),
            ("by_deployment", "phase"), ("by_deployment", "uniboost"), ("by_deployment", "v19")))
        write(extra / "comparison.csv", followup)
        write(extra / "effects.csv", extra_effects)
        write(extra / "decisions.csv", diagnostics(more))
    checkpoint = root / "checkpoint"
    if (checkpoint / "lanes.jsonl").is_file():
        rows = compare([checkpoint])
        keys = {(ds, scenario, q, level, method)
                for ds, scenario, q, level, _ in study.plan("checkpoint")
                for method in ("bc2", "ppo1", "ppo1_window", "ppo2", "v19", "uniboost")}
        if keys != {(r["dataset"], r["scenario"], r["queues"], r["load"], r["policy"])
                    for r in rows} or any(r["completed_requests"] != study.BLOCK for r in rows):
            raise ValueError("incomplete checkpoint evaluation")
        pairs = (("ppo1", "ppo1_window"), ("ppo1", "bc2"), ("ppo1", "ppo2"),
                 ("ppo2", "bc2"), ("ppo1", "v19"), ("ppo1", "uniboost"))
        write(checkpoint / "comparison.csv", rows)
        write(checkpoint / "effects.csv", contrasts(rows, pairs))
        write(checkpoint / "decisions.csv", diagnostics([checkpoint]))


if __name__ == "__main__":
    main()
