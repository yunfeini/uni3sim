"""Compare new strategies to matched V5 baselines on ServeGen validation only."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_heads as heads
from phase_gate import PhaseGate
from report_phase_study import contrasts

HEAD_PAIRS = (
    ("split_plain", "event_bc"),
    ("split_bc", "paired_bc"),
    ("split_ppo", "paired_ppo"),
    ("paired_bc", "event_bc"),
    ("split_bc", "split_plain"),
    ("split_ppo", "split_bc"),
)


def interference(root, source, states):
    """Measure sensitivity to the P-only penalty on identical visited states."""
    rows = []
    for scenario, xs in states.items():
        role = "prefill" if scenario == sim.PD else "colocated"
        for layout, models in (
            ("shared", [source / f"{m}.npz" for m in ("event_bc", "paired_bc")]),
            ("split", [heads.path(root, m, scenario) for m in heads.HEADS[:2]]),
        ):
            outputs = []
            for model in models:
                gate = PhaseGate(
                    heads.gate(source, scenario, True, model)["phase_gate"], role
                )
                outputs.append(
                    [
                        math.exp(lp) if a else 1 - math.exp(lp)
                        for a, lp in map(gate.policy, xs)
                    ]
                )
            diffs = [b - a for a, b in zip(*outputs)]
            rows.append(
                {
                    "role": role,
                    "layout": layout,
                    "events": len(xs),
                    "switches": sum((a > 0.5) != (b > 0.5) for a, b in zip(*outputs)),
                    "mean_abs_shift": mean(map(abs, diffs)) if diffs else None,
                    "mean_shift": mean(diffs) if diffs else None,
                }
            )
    cal.write(root / "interference.csv", rows)


def summarize(root, source, stage="heads", models=(), extra=()):
    heads.freeze(root, source)
    rows = []
    seen = defaultdict(set)
    signatures = {}
    states = defaultdict(list)
    paths = [source / "evaluation", root / "heads_eval"]
    if extra:
        paths.append(root / "rank_eval")
    for folder in paths:
        for line in (folder / "lanes.jsonl").read_text().splitlines():
            data = json.loads(line)
            ds, scenario, q, level, name = data["key"]
            key = (ds, scenario, q, level)
            rec = data["lanes"]["0"][1]
            payload = json.loads(Path(rec["result_json"]).read_text())
            sig = payload["arrival_process"]["request_stream_sha256"]
            if (
                signatures.setdefault(key, sig) != sig
                or name in seen[key]
                or rec["metrics"]["completed_requests"] != 24
            ):
                raise ValueError("unmatched evaluation")
            seen[key].add(name)
            gates = {
                s["phase_gate"]["role"]: s["phase_gate"]
                for s in sim.run.phase.rr.grid.policy_stats_by_pool(payload).values()
            }
            target = gates["prefill" if scenario == sim.PD else "colocated"]
            if name == "paired_bc":
                states[scenario].extend(step["x"] for step in target["trajectory"])
            rows.append(
                {
                    "dataset": ds,
                    "scenario": scenario,
                    "queues": q,
                    "load": level,
                    "policy": name,
                    "reward": rec["reward"],
                    **rec["metrics"],
                    "events": target["events"],
                    "shortest": target["counts"]["shortest"],
                }
            )
    expected = {*sim.methods("evaluation"), *heads.HEADS, *models}
    windows = cal.prepare(source, "validation")
    if set(seen) != {tuple(t[:4]) for t in sim.grid(windows, "evaluation")} or any(
        v != expected for v in seen.values()
    ):
        raise ValueError("incomplete validation grid")
    cal.write(root / (stage + "_comparison.csv"), rows)
    interference(root, source, states)
    pairs = extra or HEAD_PAIRS
    results = contrasts(rows, pairs)
    cal.write(root / (stage + "_effects.csv"), results)
    cal.write(
        root / (stage + "_loads.csv"),
        [
            {"load": l, **r}
            for l in cal.LOADS
            for r in contrasts([a for a in rows if a["load"] == l], pairs)
        ],
    )
    for r in results:
        print(
            r["policy"],
            r["reference"],
            r["scenario"],
            r["wins"],
            r["ties"],
            r["losses"],
            *[
                round(r[k], 6)
                for k in ("delta_reward", "e2e_mean_s_pct", "e2e_p99_s_pct")
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--root", type=Path, default=heads.ROOT)
    args = p.parse_args()
    summarize(args.root.resolve(), args.source.resolve())
