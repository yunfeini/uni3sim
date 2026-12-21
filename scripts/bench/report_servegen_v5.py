"""Score frozen actors and held-out ServeGen interventions, with no actor updates."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
import servegen_data as sg
from phase_gate import PhaseGate, ResidualEstimator
from report_phase_study import contrasts, diagnostics

PAIRS = (
    ("local", "frozen"),
    ("event_bc", "local"),
    ("paired_bc", "event_bc"),
    ("paired_ppo", "paired_bc"),
    ("paired_ppo", "local"),
    ("paired_ppo", "frozen"),
)


def calibration(root):
    sim.lock(root)
    windows = cal.prepare(root, "validation")
    prior = json.loads((root / "prior.json").read_text())
    selected = cal.selection(root)["winner"]
    results = cal.evaluate(
        prior, windows, dict.fromkeys(["frozen", "rolling", selected])
    )
    # Recreate the original prior from ServeGen, without touching V4 test files.
    results.extend(
        {**row, "method": "v4_prior"}
        for row in cal.evaluate(sg.build()["prior"], windows, ["frozen"])
    )
    # One shared history per size class, with clients interleaved round-robin.
    # This is a separate stress replay, not additional independent validation data.
    by_size = defaultdict(list)
    for w in windows.values():
        by_size[w["model"]].append(w["pairs"])
    for size, streams in by_size.items():
        pairs = [pair for step in zip(*streams, strict=True) for pair in step]
        for name in dict.fromkeys(["frozen", "rolling", selected]):
            for score in cal.score(
                prior, pairs, cal.OPTIONS.get(name), rolling=name == "rolling"
            ):
                results.append(
                    {"dataset": size, "mode": "mixed", "method": name, **score}
                )
    cal.write(root / "validation_scores.csv", results)
    groups = defaultdict(list)
    for row in results:
        groups[row["mode"], row["attained"], row["method"]].append(row)
    summary = []
    for (mode, a, method), rows in sorted(groups.items()):
        summary.append(
            {
                "mode": mode,
                "attained": a,
                "method": method,
                "streams": len(rows),
                "requests": sum(r["n"] for r in rows),
                **{
                    k: mean(r[k] for r in rows)
                    for k in ("crps", "mae", "bias", "coverage90")
                },
            }
        )
    cal.write(root / "calibration.csv", summary)
    for row in summary:
        if row["attained"] == 1:
            print(row)


def analyze_pairs(root, split, events):
    kernel = cal.selection(root)["kernel"]
    actors = {
        name: PhaseGate(
            sim.policy(root, "evaluation", sim.PD, name, None, 0, kernel)["phase_gate"],
            "prefill",
        )
        for name in sim.MODELS
    }
    output = []
    for contrast, a, b in credit.contrasts(events):
        row = dict(contrast)
        for name, actor in actors.items():
            gap = 0.0
            predicted = []
            for d, e in enumerate((a, b)):
                action, logp = actor.policy(e["state"]["x"])
                p = math.exp(logp)
                row[f"{name}_prob{d}"] = p if action else 1 - p
                predicted.append(action)
                # Instantaneous regret on the same two fixed baseline prefixes.
                delta = e["delta_shortest"]
                gap += max(delta, 0.0) - action * delta
            row[f"{name}_regret"] = gap / 2
            row[f"{name}_switch"] = predicted[0] != predicted[1]
            row[f"{name}_both"] = all(
                v == int(e["delta_shortest"] > 0) for v, e in zip(predicted, (a, b))
            )
        output.append(row)
    if not output:
        raise ValueError("no matched contrasts")
    cal.write(root / f"{split}_pairs.csv", output)
    used = [r for r in output if r["informative"]]
    return {
        "events": len(events),
        "used": sum(r["used"] for r in events),
        "changed_set": sum(r["changed_set"] for r in events),
        "aligned": len(output),
        "informative": len(used),
        "reversals": sum(r["reversal"] for r in used),
        **{
            name: {
                "both_correct": sum(r[name + "_both"] for r in used),
                "correct_reversals": sum(
                    r[name + "_both"] and r["reversal"] for r in used
                ),
                "switches": sum(r[name + "_switch"] for r in used),
                "regret": mean(r[name + "_regret"] for r in used) if used else None,
            }
            for name in actors
        },
    }


def paired_audit(root):
    sim.lock(root)
    teacher = json.loads((root / "teacher_map.json").read_text())
    validation = credit.events(credit.verified(root, "interventions"))
    cal.pin(root / "validation_events.json", validation)
    result = {
        stage: analyze_pairs(root, stage, rows)
        for stage, rows in (("teacher", teacher), ("validation", validation))
    }
    cal.pin(root / "credit.json", result)
    print(result)


def first_forecasts(root, groups):
    # Compare both forecasts on exactly the requests seen by the local policy.
    blocks = cal.blocks(cal.prepare(root, "validation"))
    frozen = ResidualEstimator(json.loads((root / "prior.json").read_text()))
    rows = []
    for (ds, scenario, _, level), runs in groups.items():
        targets = {r["request_id"]: r for r in blocks[ds]["rows"]}
        role = "decode" if scenario == sim.PD else "colocated"
        gate = runs["local"]["pools"][role]
        for rid, record in gate["forecasts"].items():
            r = targets[rid]
            x, a = record["prompt"], record["attained"]
            y = r["output_tokens"] - a
            if y <= 0 or x != r["input_tokens"] or record["updates"] >= gate["updates"]:
                raise ValueError("invalid forecast")
            pred = frozen.predict(x, a)[0]
            if record["updates"] == 0 and abs(pred - record["prediction"]) > 1e-8:
                raise ValueError("noncausal cold start")
            rows.append(
                {
                    "dataset": ds,
                    "load": level,
                    "role": role,
                    "id": rid,
                    **record,
                    "remaining": y,
                    "frozen": pred,
                    "frozen_ae": abs(pred - y),
                    "local_ae": abs(record["prediction"] - y),
                }
            )
    cal.write(root / "forecasts.csv", rows)
    for role in ("decode", "colocated"):
        sample = [r for r in rows if r["role"] == role]
        if sample:
            print(
                role,
                len(sample),
                *[mean(r[k] for r in sample) for k in ("frozen_ae", "local_ae")],
            )


def evaluation(root):
    sim.lock(root)
    groups = credit.verified(root, "evaluation")
    rows = []
    for (ds, scenario, q, level), runs in sorted(groups.items()):
        for policy, r in sorted(runs.items()):
            rows.append(
                {
                    "dataset": ds,
                    "scenario": scenario,
                    "queues": q,
                    "load": level,
                    "policy": policy,
                    "reward": r["reward"],
                    **r["metrics"],
                }
            )
    cal.write(root / "comparison.csv", rows)
    effects = contrasts(rows, PAIRS)
    cal.write(root / "effects.csv", effects)
    cal.write(
        root / "by_load.csv",
        [
            {"load": level, **r}
            for level in cal.LOADS
            for r in contrasts([row for row in rows if row["load"] == level], PAIRS)
        ],
    )
    cal.write(root / "decisions.csv", diagnostics([root / "evaluation"]))
    first_forecasts(root, groups)
    for r in effects:
        if r["scenario"] == "all":
            print(
                *(
                    r[k]
                    for k in (
                        "policy",
                        "reference",
                        "wins",
                        "ties",
                        "losses",
                        "delta_reward",
                        "e2e_mean_s_pct",
                        "e2e_p99_s_pct",
                    )
                )
            )
    counts = {}
    for stage in ("teacher", "online", "interventions", "evaluation"):
        runs = groups if stage == "evaluation" else credit.verified(root, stage)
        counts[stage] = Counter(
            r["status"] for group in runs.values() for r in group.values()
        )
        if stage in ("teacher", "online"):
            saved = json.loads(
                (
                    root
                    / (
                        "teacher_map.json"
                        if stage == "teacher"
                        else "online_events.json"
                    )
                ).read_text()
            )
            actual = credit.events(runs)
            if actual != [
                {k: v for k, v in row.items() if k != "advantage"} for row in saved
            ]:
                raise ValueError("different training events")
    sources = []
    for split in cal.manifest():
        for ds, w in cal.prepare(root, split).items():
            sources.append(
                {
                    "split": split,
                    "dataset": ds,
                    "model": w["model"],
                    "client": w["client"],
                    "family": w["arrival"][0],
                    "cv": w["cv"],
                    "rate": w["rate"],
                    "mean_input": w["mean_in"],
                    "mean_output": w["mean_out"],
                    "samples": len(w["pairs"]),
                    "native": w["simulate"],
                }
            )
    cal.write(root / "coverage.csv", sources)
    cal.pin(
        root / "audit.json",
        {
            "native_runs": counts,
            "clients": Counter(w["split"] for w in sources),
            "client_disjoint": True,
            "external_test_traces": 0,
            "matched_inputs_and_policies": True,
        },
    )
    sim.lock(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=cal.ROOT)
    p.add_argument(
        "--part", choices=("calibration", "pairs", "evaluation", "all"), default="all"
    )
    opt = p.parse_args()
    for stage, fn in (
        ("calibration", calibration),
        ("pairs", paired_audit),
        ("evaluation", evaluation),
    ):
        if opt.part in ("all", stage):
            fn(opt.root.resolve())
