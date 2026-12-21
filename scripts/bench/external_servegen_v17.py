"""Paired frozen-actor tests. Reuse only identical action trajectories."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from statistics import mean

import report_compare_servegen_v16 as ref
import servegen_v17 as study

ROOT = study.ROOT
rr, train, exp = ref.rr, ref.train, ref.exp
PD = ref.PD
LABEL = "V17-PG"


def matches(pools, cfg):
    events = pools["prefill-0"]["phase_gate"]["subset_events"]
    retired = set()
    for e in events:
        if cfg["model"]["kind"] == "committee_v17":
            from src.serving.schedule.policy.risk_actor import committee

            e["obs"] = dict(e["obs"], retired=e["window"] in retired)
            _, e["obs"]["offered"] = committee(e["obs"], **cfg)
            if e["obs"]["offered"]:
                retired.add(e["window"])
        n, _ = study.old.actor.decide(e["obs"], window=e["window"], **cfg)
        if n != e["action"]:
            return False
    return True


def lane(a, job, model, label):
    args, cell, trace = job
    _, raw, pools = ref.checked(*job)
    ref.replay_v16(pools, cell["spec"]["phase_gate"]["subset_actor"]["wait"])
    cfg = deepcopy(cell["spec"])
    gate = cfg["phase_gate"]["subset_actor"]["wait"]
    gate["model"] = model
    if matches(pools, gate):
        ref.replay_v16(pools, gate)
        return raw, pools, True
    fresh = deepcopy(args)
    fresh.out_dir = str(ROOT / "external" / a)
    alternative = (fresh, dict(cell, spec=cfg, policy=label), trace)
    rr.run_lane(*alternative)
    _, new, p = ref.checked(*alternative)
    if (
        new["arrival_process"]["request_stream_sha256"]
        != raw["arrival_process"]["request_stream_sha256"]
    ):
        raise ValueError("input mismatch")
    ref.replay_v16(p, gate)
    return new, p, False


def warm_case(entry, model, label):
    (ds, load, _), _, block, job = entry
    raw, pools, reuse = lane("warm", job, model, label)
    s = raw["scheduler_runtime"]["prefill-0"]["period_summary"]["test"]
    if s["n"] != len(block) or any(p.get("preemptions", 0) for p in pools.values()):
        raise ValueError("incomplete test")
    scale = mean(r["input_tokens"] + r["output_tokens"] for r in block) / 250.0
    s["reward"] = -(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000.0
    row = ref.observation(
        "Warm",
        PD,
        ds,
        ref.warm.OFFSET,
        1,
        load,
        rr.grid.LOAD_SCALES[ds][load],
        label,
        s["n"],
        s,
        0,
    )
    return row, reuse


def run(a, joint=False):
    name = "committee.json" if joint else "risk.json"
    label = "V17-Guard" if joint else LABEL
    prefix = "guard_" if joint else ""
    model = json.loads((ROOT / name).read_text())
    frozen = model["models"] if joint else [model]
    if any(
        m["training"] != exp.sg.sha(study.prev.teacher.ROOT / "training.json")
        for m in frozen
    ):
        raise ValueError("training drift")
    exp.cal.pin(
        ROOT / (prefix + "external_lock.json"),
        {
            "model": exp.sg.sha(ROOT / name),
            "base": exp.sg.sha(ref.root / "frozen.json"),
        },
    )
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs = {
            pool.submit(warm_case, entry, model, label): entry[0]
            for entry in ref.warm.jobs(a)
            if entry[0][2] == "V16-PG"
        }
        rows = []
        for f in as_completed(jobs):
            row, reuse = f.result()
            rows.append(dict(row, identical=int(reuse)))
            print(jobs[f], "identical" if reuse else "rerun", flush=True)
    baselines = ref.warm_rows(a)
    rows.sort(key=lambda r: (r["source"], r["load"]))
    pairs = []
    for r in rows:
        for b in baselines:
            if any(r[k] != b[k] for k in ref.KEY):
                continue
            pairs.append(
                {
                    "source": r["source"],
                    "load": r["load"],
                    "baseline": b["method"],
                    "gain": r["reward"] - b["reward"],
                    **{k + "_pct": 100 * (r[k] / b[k] - 1) for k in ref.METRICS},
                }
            )
    if len(rows) != 6 or len(pairs) != 12:
        raise ValueError("missing cells")
    exp.cal.write(ROOT / (prefix + "warm_cells.csv"), rows)
    exp.cal.write(ROOT / (prefix + "warm_paired.csv"), pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--guard", action="store_true")
    selection, remaining = parser.parse_known_args()
    import sys

    sys.argv[1:] = remaining
    run(train.options(), selection.guard)
