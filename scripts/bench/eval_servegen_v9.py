"""Evaluate frozen V9 actors with exact replay of identical greedy trajectories."""

import json
from pathlib import Path

import eval_servegen_v8 as ev
import numpy as np
import reference_servegen_v9 as ref
import servegen_calibration as cal
import servegen_v9 as study
import train_servegen_v9 as train
from compare_replicas import merge
from phase_gate import PhaseGate
from report_phase_study import contrasts
from residual_actor import changes_admission

STAGES = ("q1", "fresh", "q2", "fresh_q2", "new_q1", "new_q2")


def gates(cfg, sc):
    roles = ("prefill", "decode") if sc == ref.sim.PD else ("colocated",)
    return {r: PhaseGate(cfg["phase_gate"], r) for r in roles}


def replay(policies, records, own=False):
    """Identical action at every visited conflict implies identical next state."""
    events = []
    for lane, (_, rec) in sorted(records.items()):
        payload = json.loads(Path(rec["result_json"]).read_text())
        pools = ref.sim.run.phase.rr.grid.policy_stats_by_pool(payload)
        seen = set()
        for pool in pools.values():
            p = pool["phase_gate"]
            role = p["role"]
            if (
                role in seen
                or p["mode"] != "residual_actor"
                or p["events"] != len(p["trajectory"])
            ):
                raise ValueError("incomplete residual trace")
            seen.add(role)
            gate = policies[role]
            for i, s in enumerate(p["trajectory"]):
                base = gate.policy(s["x"])[0]
                if base != s["base_action"] or s["logp"] is not None:
                    raise ValueError("invalid greedy reference")
                info = {}
                pick, _, pred = gate.residual.decide(
                    s["features"], s["items"], base, audit=info
                )
                if pick != s["action"]:
                    if own:
                        raise ValueError("native and replay actions disagree")
                    return None
                if own:
                    np.testing.assert_allclose(pred, s["prediction"], atol=1e-10)
                    for k, v in info.items():
                        if s[k] != v:
                            raise ValueError("guard audit drift")
                events.append(
                    {
                        "lane": lane,
                        "role": role,
                        "index": i,
                        "override": int(pick != base),
                        "changes_admission": int(changes_admission(s["items"])),
                        "harm_probability": info.get("harm_probability"),
                    }
                )
        if seen != set(policies):
            raise ValueError("pool mismatch")
    return events


def references(a, stage):
    if stage.startswith("new"):
        w = ref.fresh(a.root)
        p = a.root / stage.replace("new", "reference")
        return w, ev.lanes(p, ref.BASE)
    g = ev.lanes(a.v8 / stage, ref.BASE)
    if stage.startswith("fresh"):
        return ref.prev.windows(a.v8, "fresh"), g
    folder = a.v6 / "heads_eval" if stage == "q1" else a.v7 / "replicas"
    g.update(ev.lanes(folder, [ev.BASE]))
    return cal.prepare(a.source, "validation"), g


def assess(a, stage):
    if stage not in STAGES:
        raise ValueError("unknown stage")
    train.lock(a)
    q = 2 if stage.endswith("q2") else 1
    w, groups = references(a, stage)
    contexts = [(ds, sc, q, l) for ds, sc, _, l, _ in ref.sim.grid(w, "validation")]
    if set(groups) != {(*ctx, m) for ctx in contexts for m in ref.BASE}:
        raise ValueError("incomplete reference")
    methods = ["risk"] if q == 2 else ["risk", "stratified", "budget", "admission"]
    signatures = {}
    rows, events = [], []
    traces = {}

    def add(ctx, name, origin, records, decisions):
        row, sig = merge((*ctx, origin), records)
        if row["completed_requests"] != 24 or signatures.setdefault(ctx, sig) != sig:
            raise ValueError("unmatched streams")
        rows.append({**row, "policy": name, "trajectory_source": origin})
        for event in decisions:
            events.append(
                {
                    "dataset": ctx[0],
                    "scenario": ctx[1],
                    "queues": q,
                    "load": ctx[3],
                    "policy": name,
                    **event,
                }
            )

    refs = {
        sc: gates(ref.prev.config(a.v8, a.source, a.v6, sc, "updated"), sc)
        for sc in (ref.sim.PD, ref.sim.CO)
    }
    for ctx in contexts:
        add(ctx, ev.BASE, ev.BASE, groups[(*ctx, ev.BASE)], [])
        rec = groups[(*ctx, "updated")]
        traces[ctx] = {"updated": rec}
        add(ctx, "updated", "updated", rec, replay(refs[ctx[1]], rec, True))
    for name in methods:
        configs = {sc: train.config(a, sc, name) for sc in (ref.sim.PD, ref.sim.CO)}
        models = {sc: gates(cfg, sc) for sc, cfg in configs.items()}
        need = set()
        for ctx in contexts:
            for origin, records in traces[ctx].items():
                decisions = replay(models[ctx[1]], records)
                if decisions is not None:
                    add(ctx, name, origin, records, decisions)
                    break
            else:
                need.add(ctx)
        print(stage, name, "divergent", len(need), flush=True)
        if not need:
            continue
        requested = {(d, s) for d, s, _, _ in need}

        def build(ds, sc, method, requested=requested, configs=configs):
            return configs[sc] if (ds, sc) in requested else None

        runs = ref.grid(a, stage + "_" + name, w, q, [name], build)
        if set(runs) != {(*ctx, name) for ctx in need}:
            raise ValueError("incomplete native branches")
        for ctx in sorted(need):
            rec = runs[(*ctx, name)]
            traces[ctx][name] = rec
            add(ctx, name, name, rec, replay(models[ctx[1]], rec, True))
    pairs = [("risk", ev.BASE), ("risk", "updated")]
    if q == 1:
        pairs += [
            ("budget", "updated"),
            ("stratified", "budget"),
            ("admission", "stratified"),
            ("risk", "admission"),
        ]
    effects = contrasts(rows, pairs)
    loo = [
        {"excluded_client": c, **r}
        for c in sorted({r["dataset"].split("_")[2] for r in rows})
        for r in contrasts(
            [r for r in rows if r["dataset"].split("_")[2] != c], pairs[:2]
        )
    ]
    for suffix, values in (
        ("comparison", rows),
        ("events", events),
        ("effects", effects),
        ("loads", ev.v7.by_load(rows, pairs)),
        ("leave_one_out", loo),
    ):
        cal.write(a.root / f"{stage}_{suffix}.csv", values)
    for r in effects:
        print(
            stage,
            r["policy"],
            r["reference"],
            r["scenario"],
            r["wins"],
            r["ties"],
            r["losses"],
            *(
                round(r[k], 6)
                for k in ("delta_reward", "e2e_mean_s_pct", "e2e_p99_s_pct")
            ),
        )
    train.lock(a)


if __name__ == "__main__":
    args = study.options()
    for stage in args.stages or STAGES:
        assess(args, stage)
