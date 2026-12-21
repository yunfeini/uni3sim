"""Frozen V8 comparisons on reused and new ServeGen clients."""

import json
from pathlib import Path

import eval_servegen_actor as v7
import numpy as np
import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_heads as heads
import servegen_v8 as study
import train_servegen_v8 as train
from compare_replicas import merge
from phase_gate import ACTOR_FEATURES, ROLES
from report_phase_study import contrasts
from residual_actor import MARGIN, ResidualPolicy, accept

BASE = "split_ppo"
MAIN = ("updated", BASE)
PAIRS = (
    MAIN,
    ("updated", "online_actor"),
    ("residual", BASE),
    ("multi", "residual"),
    ("sets", "multi"),
    ("updated", "sets"),
)


def lanes(folder, names):
    result = {}
    for line in (folder / "lanes.jsonl").read_text().splitlines():
        row = json.loads(line)
        k = tuple(row["key"])
        if k[-1] in names:
            if k in result:
                raise ValueError("duplicate context")
            result[k] = row["lanes"]
    return result


def audit(key, records):
    ds, scenario, q, level, name = key
    for lane, (_, record) in records.items():
        payload = json.loads(Path(record["result_json"]).read_text())
        pools = sim.run.phase.rr.grid.policy_stats_by_pool(payload)
        gates = {p["phase_gate"]["role"]: p["phase_gate"] for p in pools.values()}
        roles = ROLES[:2] if scenario == sim.PD else ROLES[2:]
        if len(pools) != len(roles) or set(gates) != set(roles):
            raise ValueError("deployment mismatch")
        if name not in train.METHODS:
            v7.check_modes(name, gates)
            continue
        for gate in gates.values():
            steps = gate["trajectory"]
            if gate["mode"] != "residual_actor" or len(steps) != gate["events"]:
                raise ValueError("missing residual actor")
            flips = 0
            for s in steps:
                switch = accept(s["prediction"], name != "residual")
                if switch != (s["action"] != s["base_action"]) or s["logp"] is not None:
                    raise ValueError("invalid greedy decision")
                flips += int(switch)
            yield {
                "dataset": ds,
                "scenario": scenario,
                "queues": q,
                "load": level,
                "policy": name,
                "lane": lane,
                "role": gate["role"],
                "events": len(steps),
                "proposed": sum(s["prediction"][0] > MARGIN for s in steps),
                "overrides": flips,
            }


def sensitivity(rows):
    """Drop both loads of a client together, without retraining or tuning."""

    def client(r):
        return int(r["dataset"].split("_")[2])

    return [
        {"excluded_client": c, **effect}
        for c in sorted({client(r) for r in rows})
        for effect in contrasts([r for r in rows if client(r) != c], (MAIN,))
    ]


def summarize(root, stage, groups, expected, pairs):
    if set(groups) != expected:
        raise ValueError("incomplete comparison")
    seen = {}
    rows, decisions = [], []
    for key, records in sorted(groups.items()):
        row, sig = merge(key, records)
        if seen.setdefault(key[:-1], sig) != sig or row["completed_requests"] != 24:
            raise ValueError("different request streams")
        decisions.extend(audit(key, records))
        rows.append(row)
    effects = contrasts(rows, pairs)
    for suffix, values in (
        ("comparison", rows),
        ("effects", effects),
        ("loads", v7.by_load(rows, pairs)),
        ("leave_one_out", sensitivity(rows)),
        ("actions", decisions),
    ):
        cal.write(root / f"{stage}_{suffix}.csv", values)
    for r in effects:
        print(
            stage,
            *(
                r[k]
                for k in ("policy", "reference", "scenario", "wins", "ties", "losses")
            ),
            *(
                round(r[k], 6)
                for k in ("delta_reward", "e2e_mean_s_pct", "e2e_p99_s_pct")
            ),
        )


def paired_audit(root, source):
    """Score all checkpoints on the same online prefixes with both returns."""
    rows = train.rows(root, source, "online")
    out = []
    for name in train.METHODS:
        for role in ROLES:
            actor = ResidualPolicy(
                (root / name / (role + ".npz")).read_bytes(), ACTOR_FEATURES, role
            )
            for r in rows:
                if r["role"] != role:
                    continue
                s = r["state"]
                z = actor.predict(s["features"], s["items"], s["base_action"])
                if name == "sets":
                    np.testing.assert_allclose(z, s["prediction"], atol=1e-9)
                sign = 1 - 2 * s["base_action"]
                gain = sign * r["delta_shortest"]
                action = accept(z, actor.multi)
                out.append(
                    {
                        "policy": name,
                        "dataset": r["dataset"],
                        "index": r["index"],
                        "role": role,
                        "proposal": int(z[0] > MARGIN),
                        "accepted": int(action),
                        "gain_if_switched": gain,
                        "mean_gain_if_switched": sign * r["components"]["e2e_mean_n"],
                        "regret": max(gain, 0.0) - action * gain,
                    }
                )
    cal.write(root / "paired_audit.csv", out)


STAGES = ("q1", "fresh", "q2", "fresh_q2")


def validate(root, source, previous, v7_dir, workers, stages=STAGES):
    def check():
        v7.check_lock(v7_dir, source, previous)
        train.lock(root, previous, v7_dir)
        train.lock(root, previous, v7_dir, final=True)

    check()
    paired_audit(root, source)
    for stage in stages:
        if stage not in STAGES:
            raise ValueError("unknown evaluation stage")
        fresh = stage.startswith("fresh")
        windows = (
            train.windows(root, "fresh") if fresh else cal.prepare(source, "validation")
        )
        q = 2 if stage.endswith("q2") else 1
        contexts = [
            (d, s, q, l, 0) for d, s, _, l, _ in sim.grid(windows, "evaluation")
        ]
        methods = train.METHODS if stage == "q1" else MAIN if fresh else ("updated",)

        def builder(ds, sc, name, index):
            return train.config(root, source, previous, sc, name)

        if q == 1:
            heads.run_grid(
                root,
                source,
                stage,
                "validation",
                methods,
                builder,
                workers,
                windows=windows,
            )
        else:
            blocks = cal.blocks(windows)

            def provider(ds, level, start, blocks=blocks):
                b = blocks[ds]
                return b["rows"], 1.0, source / "prior.json", b["scale"]

            def configure(name, param, prior, ds, rows, start, scenario):
                return builder(ds, scenario, name, 0)

            sim.run.phase.run_stage(
                root,
                stage,
                dict.fromkeys(methods),
                workers,
                contexts=contexts,
                configure=configure,
                data_provider=provider,
            )
        groups = lanes(root / stage, methods)
        if stage == "q1":
            groups.update(lanes(previous / "heads_eval", [BASE]))
            groups.update(lanes(v7_dir / "actor_eval", ["online_actor"]))
        elif stage == "q2":
            groups.update(lanes(v7_dir / "replicas", [BASE, "online_actor"]))
        pairs = PAIRS if stage == "q1" else (MAIN,) if fresh else PAIRS[:2]
        expected = {
            (d, s, q, l, m)
            for d, s, _, l, _ in contexts
            for m in {a for p in pairs for a in p}
        }
        summarize(root, stage, groups, expected, pairs)
        check()


if __name__ == "__main__":
    validate(*study.options())
