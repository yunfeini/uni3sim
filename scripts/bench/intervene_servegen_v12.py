"""Pack independent one-shot P admission and KV interventions into native runs."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import servegen_v12 as exp

ACTIONS = [
    ("base", -1),
    *((kind, i) for kind in ("P", "H") for i in range(exp.N)),
    ("check", -1),
]


def probe(a, w, level, downstream):
    j = w["levels"].index(level, exp.WARM)
    template = w["rows"][j * exp.N : (j + 1) * exp.N]
    spec = exp.config(a, "S" + downstream)
    gate = spec["phase_gate"]
    # A constant prior plus empty queues isolates branches in a single run.
    gate.pop("local_residual")
    gate["freeze_estimator"] = True
    gate["hold_prefill_once"] = []
    gate["hold_handoff_once"] = []
    rows = []
    for k, (kind, target) in enumerate(ACTIONS):
        for i, r in enumerate(template):
            rid = f"sg_trial_{k:02d}_{i:02d}"
            rows.append(
                dict(
                    r,
                    request_id=rid,
                    arrival_s=round(r["arrival_s"] + (k - j) * exp.PERIOD, 6),
                )
            )
            if i == target:
                gate[
                    "hold_prefill_once" if kind == "P" else "hold_handoff_once"
                ].append(rid)
    return rows, spec


def simulate(a):
    data = exp.prepare(a)
    root = a.root / "probes"
    memory, _ = exp.rr.grid._derive_pd_memory_policy(
        exp.rr.BENCH / "configs/qwen3-4b-k4.json", root
    )
    jobs = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for c, w in sorted(data.items(), key=lambda x: x[1]["mean_y"]):
            if (
                w["split"] != "validation"
                or a.clients
                and str(c) not in a.clients.split(",")
            ):
                continue
            for level in ("high", "low"):
                ds = f"sg_probe_{c}_{level}"
                for downstream in ("A", "S"):
                    rows, spec = probe(a, w, level, downstream)
                    trace = exp.rr.lane_trace(root, ds, rows, 1.0)
                    jobs[
                        pool.submit(
                            exp.run_one, root, memory, trace, ds, downstream, spec
                        )
                    ] = (c, level, downstream)
        failures = []
        for i, f in enumerate(as_completed(jobs)):
            if f.exception() is None:
                r = f.result()
                print(
                    i + 1, len(jobs), jobs[f], r["status"], r["elapsed_s"], flush=True
                )
            else:
                e = f.exception()
                print("FAILED", jobs[f], str(e)[-350:], flush=True)
                failures.append(jobs[f])
        if failures:
            raise RuntimeError(failures)


if __name__ == "__main__":
    simulate(exp.options())
