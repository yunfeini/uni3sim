"""Replay the seven V5 reversals and the low-load calibration regression."""

import argparse
import csv
import json
from pathlib import Path

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
from pd_times import STAGES

ROOT = cal.ROOT.with_name("servegen_v6")
REGRESSION = "sg_m-small_35_160800_low"


def verified_times(rec):
    p = json.loads(Path(rec["result_json"]).read_text())
    t = p["scheduler_runtime"]["prefill-0"]["scheduling_policy"]["pd_times"]
    for key, metric in (("mean", "e2e_mean_s"), ("tail", "e2e_p99_s")):
        if abs(sum(t[f"{s}_{key}_s"] for s in STAGES) - rec["metrics"][metric]) > 1e-8:
            raise ValueError("timing mismatch")
    return t


def cases(source):
    for name in ("teacher", "exhaustive"):
        with (source / f"{name}_pairs.csv").open() as f:
            for r in csv.DictReader(f):
                if r["reversal"] == "True":
                    yield name, r["dataset"], int(r["index"]), r


def replay(root, source, workers):
    sim.lock(source)
    blocks = {}
    for split in ("teacher", "validation"):
        blocks.update(cal.blocks(cal.prepare(source, split)))
    kernel = cal.selection(source)["kernel"]
    plan = {}
    for _, ds, i, _ in cases(source):
        for d in (0, 1):
            for j in (-1, i):
                spec = sim.policy(
                    source, "interventions", sim.PD, f"d{d}_-1", ds, 0, kernel
                )
                if j >= 0:
                    spec["phase_gate"]["cross_pool"]["flip"] = j
                plan[ds, f"d{d}_{j}"] = spec
    for m in ("local", "frozen"):
        plan[REGRESSION, m] = sim.policy(
            source, "evaluation", sim.PD, m, REGRESSION, 0, kernel
        )
    for spec in plan.values():
        spec["phase_gate"]["audit_pd_times"] = True

    def provider(ds, level, start):
        b = blocks[ds]
        return b["rows"], 1.0, source / "prior.json", b["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        return plan.get((ds, name))

    groups = sim.run.phase.run_stage(
        root,
        "handoff",
        dict.fromkeys(sorted({m for _, m in plan})),
        workers,
        contexts=[
            (ds, sim.PD, 1, blocks[ds]["load"], 0)
            for ds in sorted({k[0] for k in plan})
        ],
        configure=configure,
        data_provider=provider,
    )
    expected = {
        (ds, sim.PD, 1, blocks[ds]["load"], m): spec for (ds, m), spec in plan.items()
    }
    credit.verify_grid(root, "handoff", blocks, expected)
    previous = {}
    for stage in ("teacher", "interventions", "supplement", "evaluation"):
        for line in (source / stage / "lanes.jsonl").read_text().splitlines():
            entry = json.loads(line)
            previous[tuple(entry["key"])] = entry["lanes"]["0"][1]["reward"]
    rows = {}
    for (ds, _, _, _, m), lanes in groups.items():
        rec = lanes["0"][1]
        if abs(rec["reward"] - previous[ds, sim.PD, 1, blocks[ds]["load"], m]) > 1e-8:
            raise ValueError("V5 replay drift")
        t = verified_times(rec)
        rows[ds, m] = {"dataset": ds, "method": m, "reward": rec["reward"], **t}
    cal.write(root / "paths.csv", list(rows.values()))

    def diff(ds, x, y):
        return {
            k: rows[ds, x][k] - v
            for k, v in rows[ds, y].items()
            if k not in ("dataset", "method")
        }

    effects = []
    for split, ds, i, r in cases(source):
        a, b = [diff(ds, f"d{d}_{i}", f"d{d}_-1") for d in (0, 1)]
        for d, v in enumerate((a, b)):
            if abs(v["reward"] - float(r[f"delta{d}"])) > 1e-8:
                raise ValueError("V5 intervention drift")
        for label, v in (
            ("d0", a),
            ("d1", b),
            ("interaction", {k: b[k] - a[k] for k in a}),
        ):
            effects.append(
                {"split": split, "dataset": ds, "index": i, "contrast": label, **v}
            )
    effects.append(
        {
            "split": "evaluation",
            "dataset": REGRESSION,
            "index": -1,
            "contrast": "local_minus_frozen",
            **diff(REGRESSION, "local", "frozen"),
        }
    )
    cal.write(root / "handoff_effects.csv", effects)
    sim.lock(source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    replay(args.root.resolve(), args.source.resolve(), args.workers)
