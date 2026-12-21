"""Audit paired trajectories, dispatch sequences and matched native workloads."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import cross_study as study
import run_phase_study as phase
from compare_replicas import compare
from report_phase_study import write, diagnostics, METRICS
from phase_gate import FEATURES, PhaseGate

GROUPS = {
    "main": ("reference", "control", "ablation", "trajectory", "calibration", "adaptive", "interaction"),
    "grid": ("grid",),
    "colocated": ("colocated", "adaptive_co"),
    "replication": ("replication", "interaction_rep"),
}
PAIRS = (
    ("order_bc", "local_bc"), ("cross_bc", "order_bc"), ("cross_bc", "local_bc"),
    ("cross_bc", "trajectory_bc"), ("cross_ppo", "cross_bc"),
    ("interaction_bc", "cross_bc"), ("arrival_interaction", "arrival_bc"),
    ("arrival_ppo", "arrival"), ("arrival_ppo", "prompt"),
    ("cross_ppo", "response"), ("cross_ppo", "phase"),
    ("cross_ppo", "v19"), ("cross_ppo", "uniboost"),
    ("phase", "response"), ("calibrated", "phase"),
    ("adaptive", "calibrated"), ("adaptive", "phase"),
    ("adaptive", "v19"), ("adaptive", "uniboost"),
    ("combined", "cross_ppo"), ("combined", "adaptive"),
    ("combined", "v19"), ("combined", "uniboost"),
)


def effects(rows, label):
    cells = defaultdict(dict)
    for r in rows:
        key = (r["block"], r["dataset"], r["scenario"], r["queues"], r["load"])
        if r["policy"] in cells[key]:
            raise ValueError("duplicate cell")
        cells[key][r["policy"]] = r
    for name, ref in PAIRS:
        if not all({name, ref} <= set(c) for c in cells.values()):
            continue
        delta = np.array([c[name]["reward"] - c[ref]["reward"] for c in cells.values()])
        row = dict(group=label, policy=name, reference=ref, n=len(delta),
                   wins=int((delta > 1e-8).sum()), ties=int((abs(delta) <= 1e-8).sum()),
                   losses=int((delta < -1e-8).sum()), delta_reward=delta.mean())
        for col in METRICS:
            vals = [100*(c[name][col]/c[ref][col]-1) for c in cells.values()
                    if c[ref][col] and c[name][col] is not None]
            row[col+"_pct"] = np.mean(vals) if vals else None
        yield row


def plot_interactions(rows, path):
    """Connected dots on one reward axis. Each row is a matched P conflict."""
    height = 158 + 37*len(rows)
    red, blue = "#b73c28", "#006e86"
    span = max(abs(r[k]) for r in rows for k in ("d_arrival", "d_shortest"))
    bound = max(.01, np.ceil(span*100)/100)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" '
             'font-family="system-ui,sans-serif" font-size="14" fill="#192f43">',
             '<rect width="100%" height="100%" fill="#fff"/>',
             '<text x="24" y="33" font-size="21" font-weight="bold">P 池单次改为短输入优先的奖励变化</text>',
             f'<circle cx="30" cy="62" r="5" fill="{blue}"/><text x="44" y="67">D 池先来先服务</text>',
             f'<rect x="209" y="57" width="10" height="10" fill="{red}"/>'
             '<text x="228" y="67">D 池短剩余优先</text>',
             '<text x="895" y="67" text-anchor="end">正值表示本次调整有利</text>']
    for i in range(-2, 3):
        x = 490 + 150*i
        parts.append(f'<path d="M{x} 99 V{height-46}" stroke="{"#435062" if not i else "#dfe5e9"}"/>'
                     f'<text x="{x}" y="93" text-anchor="middle">{bound*i/2:.3f}</text>')
    for j, r in enumerate(rows):
        ds = escape(r["dataset"].split("_")[0])
        y = 118 + j*37
        left, right = r["d_arrival"], r["d_shortest"]
        a, b = [490 + v*300/bound for v in (left, right)]
        if r["reversal"]:
            parts.append(f'<rect y="{y-17}" width="920" height="34" fill="#f4b83b" opacity=".16"/>'
                         f'<text x="834" y="{y+5}" font-weight="bold">反转</text>')
        parts.append(f'<g><title>{ds} #{r["index"]+1} · {left:+.6f} / {right:+.6f}</title>'
                     f'<text x="24" y="{y+5}">{ds}  #{r["index"]+1}</text>'
                     f'<path d="M{a} {y-2} L{b} {y+2}" stroke="#8897a8" stroke-width="2"/>'
                     f'<circle cx="{a}" cy="{y-2}" r="5" fill="{blue}"/>'
                     f'<rect x="{b-4}" y="{y-2}" width="8" height="8" fill="{red}"/></g>')
    parts.append(f'<text x="24" y="{height-16}">编号从 1 开始。高亮行表示两侧相对奖励变化均达到 0.01% 且方向相反。</text></svg>')
    path.write_text("\n".join(parts))


def audit_event_maps(root):
    events = []
    for stage, file in (("teacher", "event_map.json"), ("online", "online_events.json")):
        for e in json.loads((root / file).read_text()):
            s = e["state"]
            if s["x"][-5:] != [float(e["d"]), *s["pressure"]]:
                raise ValueError("incorrect pressure inputs")
            events.append(dict(stage=stage, dataset=e["dataset"], d=e["d"], index=e["index"],
                               t=s["t"], action=s["action"], changed_order=e["changed_order"],
                               changed_set=e["changed_set"], reward=e["reward"],
                               opposite=e["alternate"], delta_shortest=e["delta_shortest"],
                               advantage=e.get("advantage"), running=s["pressure"][0],
                               waiting=s["pressure"][1], reserved=s["pressure"][2],
                               blocked=s["pressure"][3]))
    write(root / "events.csv", events)
    by_id = defaultdict(dict)
    for e in events:
        if e["stage"] == "teacher":
            by_id[e["dataset"], e["index"]][e["d"]] = e
    interactions = []
    for (ds, index), pair in sorted(by_id.items()):
        a, b = pair[0], pair[1]
        u, v = a["delta_shortest"], b["delta_shortest"]
        informative = min(abs(u/a["reward"]), abs(v/b["reward"])) >= 1e-4
        interactions.append(dict(dataset=ds, index=index, d_arrival=u, d_shortest=v,
                                 interaction=v-u, both_informative=informative,
                                 reversal=informative and u*v < 0))
    write(root / "interactions.csv", interactions)
    plot_interactions(interactions, root / "interactions.svg")


def native_actions(roots, block):
    for root in roots:
        for line in (root / "lanes.jsonl").read_text().splitlines():
            data = json.loads(line)
            ds, scenario, q, load, name = data["key"]
            if name in phase.BASELINES:
                continue
            for lane, (_, record) in data["lanes"].items():
                payload = json.loads(Path(record["result_json"]).read_text())
                pools = phase.rr.grid.policy_stats_by_pool(payload)
                for pool in pools.values():
                    g = pool["phase_gate"]
                    for i, s in enumerate(g["trajectory"]):
                        if "pressure" not in s and "recent_weight" not in s:
                            continue
                        if "pressure" in s and (s["x"][-4:] != s["pressure"] or
                                                "dispatch" not in s or s["logp"] is None):
                            raise ValueError("invalid live state")
                        yield dict(block=block, dataset=ds, scenario=scenario, queues=q, load=load,
                                   policy=name, lane=lane, role=g["role"], index=i, t=s["t"],
                                   action=s["action"], pressure=s.get("pressure"),
                                   recent_weight=s.get("recent_weight"),
                                   dispatch=s.get("dispatch"), candidates=s.get("candidates"))


def audit_rule_sensitivity(root):
    """Hold the observed P and D counts fixed. This is an actor probe, not a rollout."""
    result = []
    for stage, start in (("ablation", study.TEST), ("replication", study.REPLICATION)):
        for line in (root / stage / "lanes.jsonl").read_text().splitlines():
            data = json.loads(line)
            ds, _, _, _, policy = data["key"]
            if policy != "cross_bc":
                continue
            prior = root / stage / "configs" / (ds + ".json")
            payload = json.loads(Path(data["lanes"]["0"][1]["result_json"]).read_text())
            pools = phase.rr.grid.policy_stats_by_pool(payload)
            runs = [p["phase_gate"] for p in pools.values() if p["phase_gate"]["role"] == "prefill"]
            if len(runs) != 1:
                raise ValueError("expected one P policy")
            for model in ("order_bc", "cross_bc", "interaction_bc", "cross_ppo"):
                spec = study.cross_spec(prior, True, actor=root / (model+".npz"))
                actor = PhaseGate(spec["phase_gate"], "prefill")
                for i, step in enumerate(runs[0]["trajectory"]):
                    x = list(step["x"])
                    if x[len(FEATURES)] != 1:
                        raise ValueError("wrong D mode in sensitivity probe")
                    b, logb = actor.policy(x)
                    x[len(FEATURES)] = 0.
                    a, loga = actor.policy(x)
                    if model == "cross_bc" and b != step["action"]:
                        raise ValueError("deployed BC mismatch")
                    result.append(dict(block=start, dataset=ds, index=i, model=model,
                                       arrival_p=np.exp(loga) if a else 1-np.exp(loga),
                                       shortest_p=np.exp(logb) if b else 1-np.exp(logb),
                                       changed=int(a != b)))
    write(root / "sensitivity.csv", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    root = p.parse_args().root
    audit_event_maps(root)
    groups, counts, actions, summary = {}, [], [], []
    for label, stages in GROUPS.items():
        dirs = [root / stage for stage in stages]
        block = study.REPLICATION if label == "replication" else study.TEST
        rows = compare(dirs)
        expected = {(ds, "colocated" if label == "colocated" else study.PD, q, load, method)
                    for ds in phase.SOURCES for stage in stages for method in study.METHODS[stage]
                    for q, load in ([(1, "low"), (2, "high")] if label == "grid" else [(1, "high")])}
        actual = {(r["dataset"], r["scenario"], r["queues"], r["load"], r["policy"]) for r in rows}
        if actual != expected or any(r["completed_requests"] != phase.BLOCK for r in rows):
            raise ValueError("incomplete evaluation: "+label)
        groups[label] = [dict(block=block, **r) for r in rows]
        counts.extend(dict(block=block, **r) for r in diagnostics(dirs))
        actions.extend(native_actions(dirs, block))
        summary.extend(effects(groups[label], label))
    summary.extend(effects(groups["main"]+groups["grid"], "pd_grid"))
    for q, load in ((1, "low"), (2, "high")):
        summary.extend(effects([r for r in groups["grid"] if r["queues"] == q and r["load"] == load],
                               f"pd_q{q}_{load}"))
    summary.extend(effects(groups["main"]+groups["replication"], "pd_high"))
    write(root / "comparison.csv", [r for rows in groups.values() for r in rows])
    write(root / "decisions.csv", counts)
    write(root / "actions.csv", actions)
    write(root / "effects.csv", summary)
    audit_rule_sensitivity(root)
    for r in summary:
        print(r["group"], r["policy"], r["reference"], r["wins"], r["ties"], r["losses"],
              "reward %+.6f E2E %+.3f%% P99 %+.3f%%" %
              (r["delta_reward"], r["e2e_mean_s_pct"], r["e2e_p99_s_pct"]))


if __name__ == "__main__":
    main()
