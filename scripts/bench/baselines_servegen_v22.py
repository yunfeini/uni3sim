"""Matched warmed controls, using the very same native external trace and scorer."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from statistics import mean

import external_servegen_v20 as harness
import servegen_v22 as sim

ref = harness.ref


def control(job, policy):
    (ds, level, _), prefix, block, entry = job
    args, cell, trace = entry
    _, ub, _ = ref.checked(*entry)
    args = deepcopy(args)
    args.timeout_s = 3600
    args.out_dir = str(sim.root / "baselines")
    trial = (
        args,
        dict(cell, spec=ref.rr.grid._policy_spec(policy, {}), policy=policy),
        trace,
    )
    ref.rr.run_lane(*trial)
    _, raw, pools = ref.checked(*trial)
    if raw["arrival_process"]["request_stream_sha256"] != ub["arrival_process"][
        "request_stream_sha256"
    ] or any(
        p.get("preemptions", policy != "fcfs")
        or policy in ("sjf", "srpt")
        and p["predictor_mode"] != "online_causal"
        for p in pools.values()
    ):
        raise ValueError("invalid comparison")

    def score(r):
        s = r["scheduler_runtime"]["prefill-0"]["period_summary"]["test"]
        if s["n"] != len(block) or len(prefix) != 12:
            raise ValueError("incomplete block")
        scale = mean(q["input_tokens"] + q["output_tokens"] for q in block) / 250
        return dict(
            s,
            reward=-(3 * s["e2e"] + 0.5 * s["p99"]) / scale + 0.5 * s["out_tps"] / 1000,
        )

    s, b = score(raw), score(ub)
    row = ref.observation(
        "Warm",
        ref.PD,
        ds,
        ref.warm.OFFSET,
        1,
        level,
        ref.rr.grid.LOAD_SCALES[ds][level],
        policy.upper(),
        s["n"],
        s,
        None if policy == "fcfs" else 0,
    )
    print(ds, level, policy, flush=True)
    return dict(
        row,
        gain=s["reward"] - b["reward"],
        safe=s["p99"] <= 1.01 * b["p99"] and s["out_tps"] >= 0.99 * b["out_tps"],
        **{k + "_pct": 100 * (s[k] / b[k] - 1) for k in sim.old.audit.METRICS},
    )


if __name__ == "__main__":
    a = ref.train.options()
    jobs = [j for j in ref.warm.jobs(a) if j[0][2] == "uniboost"]
    if len(jobs) != 6:
        raise ValueError("wrong test grid")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks = [
            pool.submit(control, j, m) for j in jobs for m in ("fcfs", "sjf", "srpt")
        ]
        sim.exp.cal.write(sim.root / "baselines.csv", [f.result() for f in tasks])
