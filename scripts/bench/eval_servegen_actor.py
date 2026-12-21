"""Compare V7 actors to the frozen V6 PPO on client-matched ServeGen streams."""

import argparse
import json
from pathlib import Path

import run_servegen_v5 as sim
import servegen_actor as study
import servegen_calibration as cal
import servegen_credit as credit
import servegen_heads as heads
from compare_replicas import merge
from report_phase_study import contrasts
from servegen_handoff import verified_times

MAIN = ("online_actor", "split_ppo")
PAIRS = (
    MAIN,
    ("teacher_actor", "split_bc"),
    ("teacher_actor", "pair_only"),
    ("online_actor", "teacher_actor"),
    ("online_actor", "local"),
)
FIXED = (
    ("online_actor", "fixed_d"),
    ("fixed_d", "split_ppo"),
    ("d_only", "split_ppo"),
    ("online_actor", "d_only"),
)


def check_lock(root, source, previous):
    heads.freeze(previous, source)
    study.lock(root, previous, "teacher")
    study.lock(root, previous, "online")


def check_modes(name, gates):
    for role, g in gates.items():
        expected = "batch_actor"
        if name == "split_ppo":
            expected = "phase" if role == "decode" else "learned"
        if name == "fixed_d" and role == "decode":
            expected = "phase"
        if name == "d_only" and role == "prefill":
            expected = "learned"
        if g["mode"] != expected:
            raise ValueError(f"wrong deployed policy for {name} {role}")


def by_load(rows, pairs):
    return [
        {"load": level, **r}
        for level in cal.LOADS
        for r in contrasts([a for a in rows if a["load"] == level], pairs)
    ]


def summarize(root, rows, q):
    pairs = PAIRS if q == 1 else (MAIN,)
    summary = contrasts(rows, pairs)
    loads = by_load(rows, pairs)
    if q == 1:
        pd = [a for a in rows if a["scenario"] == sim.PD]
        summary.extend(r for r in contrasts(pd, FIXED) if r["scenario"] == sim.PD)
        loads.extend(r for r in by_load(pd, FIXED) if r["scenario"] == sim.PD)
    for name, records in (("comparison", rows), ("effects", summary), ("loads", loads)):
        cal.write(root / f"q{q}_{name}.csv", records)
    for r in summary:
        print(
            q,
            *(
                r[k]
                for k in ("policy", "reference", "scenario", "wins", "ties", "losses")
            ),
            *(
                round(r[k], 6)
                for k in ("delta_reward", "e2e_mean_s_pct", "e2e_p99_s_pct")
            ),
        )


def deployment(root, source, previous, scenario, name):
    if name == "split_ppo":
        return heads.gate(source, scenario, True, heads.path(previous, name, scenario))
    fixed = name == "fixed_d"
    hybrid = name == "d_only"
    if (fixed or hybrid) and scenario == sim.CO:
        return None
    model = root / ("online_actor" if fixed or hybrid else name)
    spec = study.config(source, previous, scenario, model, fixed_d=fixed)
    if hybrid:
        # Hold the V6 P network and its legacy D-rule bit constant.
        decode = spec["phase_gate"]["batch_actor"]["decode"]
        spec = heads.gate(
            source, scenario, True, heads.path(previous, "split_ppo", scenario)
        )
        spec["phase_gate"]["batch_actor"] = {"decode": decode}
    return spec


def evaluate(root, source, previous, workers):
    check_lock(root, source, previous)

    def builder(ds, scenario, name, index):
        spec = deployment(root, source, previous, scenario, name)
        if spec is None:
            return None
        if scenario == sim.PD:
            spec["phase_gate"]["audit_pd_times"] = True
        return spec

    groups = heads.run_grid(
        root,
        source,
        "actor_eval",
        "validation",
        [*study.METHODS, "fixed_d", "d_only"],
        builder,
        workers,
    )
    blocks = cal.blocks(cal.prepare(source, "validation"))
    old = credit.verify_grid(
        previous,
        "heads_eval",
        blocks,
        {
            (*ctx, name): heads.gate(
                source, ctx[1], True, heads.path(previous, name, ctx[1])
            )
            for ctx in groups
            for name in heads.HEADS
        },
    )
    fixed = credit.verified(source, "evaluation")
    rows, decisions, paths = [], [], []
    for key, models in sorted(groups.items()):
        ds, sc, q, level = key
        all_runs = {**models, **old[key], "local": fixed[key]["local"]}
        if len({r["signature"] for r in all_runs.values()}) != 1:
            raise ValueError("mismatched validation inputs")
        for name, rec in sorted(all_runs.items()):
            if name in models or name == "split_ppo":
                check_modes(name, rec["pools"])
            rows.append(
                {
                    "dataset": ds,
                    "scenario": sc,
                    "queues": q,
                    "load": level,
                    "policy": name,
                    "reward": rec["reward"],
                    **rec["metrics"],
                }
            )
            for role, g in rec["pools"].items():
                decisions.append(
                    {
                        "dataset": ds,
                        "scenario": sc,
                        "policy": name,
                        "role": role,
                        "events": g["events"],
                        "shortest": g["counts"]["shortest"],
                    }
                )
    for line in (root / "actor_eval" / "lanes.jsonl").read_text().splitlines():
        r = json.loads(line)
        ds, sc, _, _, name = r["key"]
        if sc == sim.PD:
            paths.append(
                {"dataset": ds, "policy": name, **verified_times(r["lanes"]["0"][1])}
            )
    cal.write(root / "decisions.csv", decisions)
    cal.write(root / "paths.csv", paths)
    summarize(root, rows, 1)
    check_lock(root, source, previous)


def replicas(root, source, previous, workers):
    check_lock(root, source, previous)
    windows = cal.prepare(source, "validation")
    blocks = cal.blocks(windows)

    def provider(ds, level, start):
        b = blocks[ds]
        return b["rows"], 1.0, source / "prior.json", b["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        return deployment(root, source, previous, scenario, name)

    def simulate(stage, methods, pd_only=False):
        contexts = [
            (d, s, 2, l, 0)
            for d, s, _, l, _ in sim.grid(windows, "evaluation")
            if not pd_only or s == sim.PD
        ]
        return sim.run.phase.run_stage(
            root,
            stage,
            dict.fromkeys(methods),
            workers,
            contexts=contexts,
            configure=configure,
            data_provider=provider,
        )

    groups = simulate("replicas", MAIN)
    # This D-only comparison was added after the Q1 analysis.
    groups.update(simulate("d_replicas", ("d_only",), pd_only=True))
    expected = {
        (d, s, 2, l, m)
        for d, s, _, l, _ in sim.grid(windows, "evaluation")
        for m in (*MAIN, "d_only")
        if m != "d_only" or s == sim.PD
    }
    if set(groups) != expected:
        raise ValueError("missing replica comparison")
    rows = []
    seen = {}
    for key, lanes in sorted(groups.items()):
        for _, rec in lanes.values():
            raw = json.loads(Path(rec["result_json"]).read_text())
            gates = [
                p["phase_gate"]
                for p in sim.run.phase.rr.grid.policy_stats_by_pool(raw).values()
            ]
            check_modes(key[-1], {g["role"]: g for g in gates})
        row, signature = merge(key, lanes)
        if (
            seen.setdefault(key[:-1], signature) != signature
            or row["completed_requests"] != 24
        ):
            raise ValueError("unpaired replicas")
        rows.append(row)
    summarize(root, [r for r in rows if r["policy"] != "d_only"], 2)
    pd = [r for r in rows if r["scenario"] == sim.PD]
    cal.write(root / "q2_d_comparison.csv", pd)
    cal.write(
        root / "q2_d_effects.csv",
        [r for r in contrasts(pd, FIXED[2:]) if r["scenario"] == sim.PD],
    )
    cal.write(
        root / "q2_d_loads.csv",
        [r for r in by_load(pd, FIXED[2:]) if r["scenario"] == sim.PD],
    )
    check_lock(root, source, previous)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--previous", type=Path, default=heads.ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    inputs = (
        args.root.resolve(),
        args.source.resolve(),
        args.previous.resolve(),
        args.workers,
    )
    evaluate(*inputs)
    replicas(*inputs)
