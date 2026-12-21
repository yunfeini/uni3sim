"""Audit source isolation, then pool replicas and report matched comparisons."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import run_servegen as run
import servegen_data as sg
from audit_phase_predictions import concordance
from compare_replicas import compare
from phase_gate import FEATURES, PhaseGate, ResidualEstimator, crps
from report_phase_study import contrasts, diagnostics, write

PAIRS = (
    ("sg_ppo", "sg_bc"),
    ("sg_bc", "phase"),
    ("sg_ppo", "phase"),
    ("sg_ppo", "v19"),
    ("sg_ppo", "uniboost"),
    ("phase", "v19"),
    ("phase", "uniboost"),
)


def audit(root):
    run.verify_frozen(root)
    source = sg.prepare(root)
    train_ids = {
        r["request_id"] for w in source["windows"].values() for r in w.get("rows", [])
    }
    signatures, timing = {}, Counter()
    prior = sg.sha(root / "prior.json")
    with TemporaryDirectory() as tmp:
        for split in ("teacher", "online", *run.TEST_METHODS):
            is_test = split in run.TEST_METHODS
            for line in (root / split / "lanes.jsonl").read_text().splitlines():
                entry = json.loads(line)
                ds, scenario, q, level, policy = entry["key"]
                if is_test:
                    if (
                        policy not in run.TEST_METHODS[split]
                        or ds not in run.phase.SOURCES
                    ):
                        raise ValueError("unexpected test arm")
                    rows = run.external_block(ds, run.TEST_START)
                    scale = run.phase.rr.grid.LOAD_SCALES[ds][level]
                    if train_ids.intersection(r["request_id"] for r in rows):
                        raise ValueError("request ID overlap")
                else:
                    if source["windows"][ds]["stage"] != split:
                        raise ValueError("invalid training source")
                    rows = source["windows"][ds]["rows"]
                    scale = source["windows"][ds]["scale"]
                for lane, (_, rec) in entry["lanes"].items():
                    selected = rows[int(lane) :: q]
                    _, digest, _ = run.phase.rr.lane_trace(Path(tmp), ds, selected, 1.0)
                    payload = json.loads(Path(rec["result_json"]).read_text())
                    if digest != payload["request_source"]["trace"]["source_sha256"]:
                        raise ValueError("unmatched native inputs")
                    actual_scale = payload["arrival_process"]["arrival_rate_scale"]
                    if not math.isclose(scale, actual_scale, rel_tol=0, abs_tol=5.1e-7):
                        raise ValueError("unmatched arrival scale")
                    label = "test" if is_test else split
                    if signatures.setdefault(digest, label) != label:
                        raise ValueError("training or test trace reused across splits")
                    timing[label, payload["performance_timing_status"]] += 1
                    if policy in run.phase.BASELINES:
                        continue
                    pools = run.phase.rr.grid.policy_stats_by_pool(payload)
                    gates = [p["phase_gate"] for p in pools.values()]
                    expected = (
                        {"colocated"}
                        if scenario == "colocated"
                        else {"prefill", "decode"}
                    )
                    if {g["role"] for g in gates} != expected or any(
                        g["updates"] for g in gates
                    ):
                        raise ValueError("wrong deployment or unfrozen estimator")
                    with Path(rec["log"]).open() as stream:
                        command = stream.readline()
                    if prior not in command:
                        raise ValueError("different prior in scheduler")
                    if policy in ("sg_bc", "sg_ppo") or split == "online":
                        model = policy if is_test else "sg_bc"
                        if sg.sha(root / (model + ".npz")) not in command:
                            raise ValueError("wrong actor")
    return {
        "disjoint": True,
        "shared_prior_sha256": prior,
        "distinct_trace_hashes": Counter(signatures.values()),
        "native_runs": {
            f"{stage}/{status}": count for (stage, status), count in timing.items()
        },
    }


def interactions(root):
    """Compare only paired teacher states differing in the D rule alone."""
    actors = {
        name: PhaseGate(
            run.spec(root / "prior.json", "pd_disagg", True, root / (name + ".npz"))[
                "phase_gate"
            ],
            "prefill",
        )
        for name in run.TEST_METHODS["actors"]
    }
    grouped = {}
    for e in json.loads((root / "teacher_map.json").read_text()):
        if e["role"] == "prefill":
            grouped.setdefault((e["dataset"], e["index"]), {})[e["d"]] = e
    for (dataset, index), pair in sorted(grouped.items()):
        if set(pair) != {0, 1}:
            continue
        a, b = pair[0], pair[1]
        left, right = a["state"], b["state"]
        x = left["x"].copy()
        x[len(FEATURES)] = 1.0
        if left["x"][len(FEATURES)] != 0 or dict(left, x=x) != right:
            continue
        used = a["used"] and b["used"]
        row = {
            "dataset": dataset,
            "index": index,
            "informative": used,
            "reversal": used and a["delta_shortest"] * b["delta_shortest"] < 0,
        }
        for d, e in pair.items():
            row[f"delta_d{d}"] = e["delta_shortest"]
            for name, actor in actors.items():
                action, logp = actor.policy(e["state"]["x"])
                row[f"{name}_p_shortest_d{d}"] = (
                    math.exp(logp) if action else 1 - math.exp(logp)
                )
        yield row


def predictions(root):
    """Score the frozen prior at entry to each role, after evaluation only."""
    data = json.loads((root / "servegen.json").read_text())
    model = ResidualEstimator(data["prior"])
    blocks = [
        (w["stage"], name, w["rows"])
        for name, w in data["windows"].items()
        if "rows" in w
    ]
    blocks.extend(
        ("test", name, run.external_block(name, run.TEST_START))
        for name in run.phase.SOURCES
    )
    for split, dataset, rows in blocks:
        for role, a in (("colocated", 0), ("decode", 1)):
            active = [r for r in rows if r["output_tokens"] > a]
            if not active:
                continue
            x = [r["input_tokens"] for r in active]
            y = [r["output_tokens"] - a for r in active]
            pred = [model.predict(v, a)[0] for v in x]
            yield {
                "split": split,
                "dataset": dataset,
                "role": role,
                "n": len(active),
                "prompt_concordance": concordance(x, y),
                "prediction_concordance": concordance(pred, y),
                "predicted": mean(pred),
                "observed": mean(y),
                "mae": mean(abs(p - t) for p, t in zip(pred, y)),
                "crps": mean(crps(*model.distribution(v, a), t) for v, t in zip(x, y)),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=sg.ROOT)
    root = p.parse_args().root.resolve()
    info = audit(root)
    dirs = [root / k for k in run.TEST_METHODS]
    rows = compare(dirs)
    expected = {
        (ds, s, q, level, name)
        for ds in run.phase.SOURCES
        for s in run.ROLES
        for q, level in ((1, "high"), (2, "high"), (1, "low"))
        for group in run.TEST_METHODS.values()
        for name in group
    }
    actual = {
        (r["dataset"], r["scenario"], r["queues"], r["load"], r["policy"]) for r in rows
    }
    if actual != expected or any(
        r["completed_requests"] != run.phase.BLOCK for r in rows
    ):
        raise ValueError("incomplete external test")
    write(root / "comparison.csv", rows)
    write(root / "decisions.csv", diagnostics(dirs))
    write(root / "interactions.csv", list(interactions(root)))
    write(root / "predictions.csv", list(predictions(root)))
    effects = contrasts(rows, PAIRS)
    write(root / "effects.csv", effects)
    by_load = []
    for q, level in ((1, "high"), (2, "high"), (1, "low")):
        subset = [r for r in rows if (r["queues"], r["load"]) == (q, level)]
        by_load.extend(
            dict(queues=q, load=level, **r) for r in contrasts(subset, PAIRS)
        )
    write(root / "by_load.csv", by_load)
    (root / "audit.json").write_text(json.dumps(info, indent=2))
    print(info)
    for r in effects:
        if r["scenario"] == "all":
            print(
                r["policy"],
                r["reference"],
                r["wins"],
                r["ties"],
                r["losses"],
                "reward {:+.6f} E2E {:+.3f}% P99 {:+.3f}%".format(
                    r["delta_reward"], r["e2e_mean_s_pct"], r["e2e_p99_s_pct"]
                ),
            )


if __name__ == "__main__":
    main()
