"""Run frozen event policy on the six matched, warmed external PD streams."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from statistics import mean

import report_servegen_v19 as report

train, table, exp = report.train, report.table, report.exp
ref, root = table.prev.last.ref, train.root


def external(entry, model):
    (ds, load, _), _prefix, block, job = entry
    args, cell, trace = job
    _, raw, pools = ref.checked(*job)
    cfg = deepcopy(cell["spec"])
    gate = cfg["phase_gate"]
    expert = gate["subset_actor"]["wait"]
    ref.replay_v16(pools, expert)
    logs = pools["prefill-0"]["phase_gate"]["subset_events"]
    offers = {e["window"]: e for e in logs if e["action"]}
    if any(w < ref.warm.WARM for w in offers):
        raise ValueError("competition in single-request warm-up")
    plan = report.plan(offers, expert["profile"], model)
    reuse = all(m == "PA" for m in plan.values())
    eligible = applied = guarded = 0
    if not reuse:
        # Re-evaluate later decisions on the actual trajectory if the test
        # block extends across a window boundary.
        fresh = deepcopy(args)
        fresh.out_dir = str(root / "external")
        fresh.timeout_s = 3600
        gate["cross_pool"]["d_shortest"] = True
        gate["joint_event"] = {"router": model}
        lane = fresh, dict(cell, spec=cfg, policy="V19"), trace
        ref.rr.run_lane(*lane)
        _, new, pools = ref.checked(*lane)
        if (
            new["arrival_process"]["request_stream_sha256"]
            != raw["arrival_process"]["request_stream_sha256"]
        ):
            raise ValueError("external input drift")
        raw = new
        actual = pools["prefill-0"]["phase_gate"]["subset_events"]
        first = min(offers)
        table.compare_events(
            [e for e in logs if e["window"] == first],
            [e for e in actual if e["window"] == first],
            plan[first],
        )
        d = pools["decode-0"]["phase_gate"]
        plan = {}
        for e in actual:
            n, _ = table.old.actor.decide(e["obs"], window=e["window"], **expert)
            if n != e["proposal"]:
                raise ValueError("proposal replay mismatch")
            if n:
                m = train.joint.select(e["obs"], expert["profile"], n, model)
                if e["arm"] != m or e["action"] != (n if m.startswith("P") else 0):
                    raise ValueError("joint policy drift")
                plan[e["window"]] = m
        for w in {int(e["t"] // exp.PERIOD) for e in d["trajectory"]}:
            log = [e for e in d["trajectory"] if int(e["t"] // exp.PERIOD) == w]
            offer = next(
                (e for e in actual if e["window"] == w and e["proposal"]), None
            )
            counts = table.verify_decode(log, offer, plan.get(w, "A"))
            eligible += counts[0]
            applied += counts[1]
            guarded += counts[2]
        if (applied, guarded) != (d["reorders"], d["guarded"]):
            raise ValueError("D guard drift")
    s = raw["scheduler_runtime"]["prefill-0"]["period_summary"]["test"]
    if s["n"] != len(block) or any(p.get("preemptions", 0) for p in pools.values()):
        raise ValueError("incomplete external block")
    scale = mean(r["input_tokens"] + r["output_tokens"] for r in block) / 250
    s["reward"] = -(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000
    row = ref.observation(
        "Warm",
        ref.PD,
        ds,
        ref.warm.OFFSET,
        1,
        load,
        ref.rr.grid.LOAD_SCALES[ds][load],
        "V19",
        s["n"],
        s,
        0,
    )
    print(ds, load, plan, applied, flush=True)
    return dict(
        row,
        choice=" ".join(plan.values()) or "no offer",
        offers=len(plan),
        eligible=eligible,
        applied=applied,
        guarded=guarded,
        reused=int(reuse),
    )


def run(a):
    model = train.load()
    ref.study.freeze(a)
    exp.cal.pin(
        root / "external_lock.json",
        {
            "model": exp.sg.sha(root / "router.json"),
            "prior": exp.sg.sha(ref.root / "frozen.json"),
        },
    )
    jobs = [e for e in ref.warm.jobs(a) if e[0][2] == "V16-PG"]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks = [pool.submit(external, entry, model) for entry in jobs]
        base = ref.warm_rows(a)
        rows = [t.result() for t in tasks]
    if len(rows) != 6 or len(base) != 12:
        raise ValueError("missing comparisons")
    out = []
    for r in rows:
        b = next(
            v
            for v in base
            if all(v[k] == r[k] for k in ref.KEY) and v["method"] == "UniBoost"
        )
        out.append(
            dict(
                r,
                **{
                    k.replace("_ms", "") + "_pct": 100 * (r[k] / b[k] - 1)
                    for k in ref.METRICS
                },
                gain=r["reward"] - b["reward"],
                safe=r["p99_ms"] <= 1.01 * b["p99_ms"]
                and r["out_tps"] >= 0.99 * b["out_tps"],
            )
        )
    exp.cal.write(root / "external.csv", out)
    exp.cal.write(root / "baselines.csv", base)


if __name__ == "__main__":
    run(ref.train.options())
