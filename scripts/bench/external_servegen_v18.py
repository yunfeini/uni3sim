"""Frozen pre-stream expert choice on the V16 Q1 PD warm test protocol."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from statistics import mean

import numpy as np
import train_servegen_v18 as train

table = train.table
ref = table.last.ref
exp, root = train.exp, train.ROOT


def history(ds, prefix, block):
    rows, _ = ref.rr.grid._load_full_trace(
        ref.rr.BENCH / "full_source_traces" / f"{ds}.csv", 4096, 8192
    )
    end = ref.warm.OFFSET - ref.warm.WARM
    older = rows[end - 96 : end]
    if len(older) != 96 or {r["request_id"] for r in older} & {
        r["request_id"] for r in prefix + block
    }:
        raise ValueError("test identifiers in history")
    encoder = table.study.previous.old.old.gauss
    return table.study.previous.old.old.profile(
        {
            k: encoder.encode(np.array([r[f] for r in older]).reshape(8, 12))
            for k, f in (("prefill", "input_tokens"), ("decode", "output_tokens"))
        }
    )


def deploy(a, entry, method):
    (ds, load, _), prefix, block, job = entry
    args, cell, trace = job
    _, raw, _ = ref.checked(*job)
    # Keep the same frozen PG expert and its prior. Only the router reads
    # source history in the history96 ablation.
    if method in ("pgSS", "pgR"):
        cfg = deepcopy(cell["spec"])
        cfg["phase_gate"]["cross_pool"]["d_shortest"] = True
        if method == "pgR":
            cfg["phase_gate"]["decode_min_probability"] = 0.60
    else:
        cfg = exp.config(a, "AS" if method == "US" else method)
        cfg.pop("audit_pd_paths")
        if method == "US":
            cfg["phase_gate"]["prefill_uniboost"] = True
    fresh = deepcopy(args)
    fresh.out_dir = str(root / "external" / method)
    fresh.timeout_s = 3600
    alternative = fresh, dict(cell, spec=cfg, policy=method), trace
    ref.rr.run_lane(*alternative)
    _, new, pools = ref.checked(*alternative)
    if (
        new["arrival_process"]["request_stream_sha256"]
        != raw["arrival_process"]["request_stream_sha256"]
    ):
        raise ValueError("unpaired streams")
    if method in ("pgSS", "pgR"):
        ref.replay_v16(pools, cfg["phase_gate"]["subset_actor"]["wait"])
    if method == "US":
        groups = [
            [{"x": r["input_tokens"], "y": r["output_tokens"]}] for r in prefix
        ] + [[]]
        table.audit.check_updates(
            groups, "prefill-0", "UB", pools["prefill-0"]["window_records"]
        )
    s = new["scheduler_runtime"]["prefill-0"]["period_summary"]["test"]
    if s["n"] != len(block) or any(p.get("preemptions", 0) for p in pools.values()):
        raise ValueError("incomplete test")
    scale = mean(r["input_tokens"] + r["output_tokens"] for r in block) / 250
    s["reward"] = -(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000
    return ref.observation(
        "Warm",
        ref.PD,
        ds,
        ref.warm.OFFSET,
        1,
        load,
        ref.rr.grid.LOAD_SCALES[ds][load],
        method,
        s["n"],
        s,
        0,
    )


def run(a):
    model = train.load()
    prior = ref.study.external_spec(a)["phase_gate"]["subset_actor"]["wait"]["profile"]
    jobs = {
        (ds, load): entry
        for entry in ref.warm.jobs(a)
        for ds, load, m in [entry[0]]
        if m == "V16-PG"
    }
    choices = {}
    predictions = []
    for (ds, load), (_, prefix, block, _) in jobs.items():
        if ds in choices:
            continue
        choices[ds] = {}
        for name, profile in (
            ("prior", prior),
            ("history96", history(ds, prefix, block)),
        ):
            choices[ds][name] = train.decide(model, profile)
            for m, pred in zip(
                train.MENU, train.predict(model, train.features(profile)), strict=True
            ):
                predictions.append(
                    dict(
                        source=ds,
                        context=name,
                        method=m,
                        selected=int(choices[ds][name] == m),
                        **dict(zip(train.HEADS, pred, strict=True)),
                    )
                )
    exp.cal.pin(
        root / "external_lock.json",
        {
            "model": exp.sg.sha(root / "router.json"),
            "base": exp.sg.sha(ref.root / "frozen.json"),
            "choices": choices,
        },
    )
    print("frozen decisions", choices, flush=True)
    exp.cal.write(root / "external_predictions.csv", predictions)
    base = ref.warm_rows(a)
    lookup = {
        (r["source"], r["load"], {"UniBoost": "UB", "V16-PG": "pg"}[r["method"]]): r
        for r in base
    }
    if len(jobs) != 6 or len(lookup) != 12:
        raise ValueError("incomplete external controls")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        todo = {
            (ds, l, m): pool.submit(deploy, a, job, m)
            for (ds, l), job in jobs.items()
            for m in sorted(set(choices[ds].values()))
            if m not in ("UB", "pg")
        }
        lookup.update({key: value.result() for key, value in todo.items()})
    rows = []
    for ds, l in jobs:
        b = lookup[ds, l, "UB"]
        for name, m in dict(UniBoost="UB", pg="pg", **choices[ds]).items():
            s = lookup[ds, l, m]
            row = dict(
                s,
                method=name,
                choice=m,
                gain=s["reward"] - b["reward"],
                **{k + "_pct": 100 * (s[k] / b[k] - 1) for k in ref.METRICS},
            )
            row["safe"] = row["p99_ms_pct"] <= 1 and row["out_tps_pct"] >= -1
            rows.append(row)
    exp.cal.write(root / "external.csv", rows)


if __name__ == "__main__":
    run(ref.train.options())
