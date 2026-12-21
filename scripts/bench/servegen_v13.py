"""Enumerate proper subsets at the first wide prefill dispatch in native PD."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import audit_servegen_v12 as audit
import servegen_v12 as exp
from subset_actor import actions

ROOT = exp.ROOT.with_name("servegen_v13")
EPS = 1e-8


def options():
    a = exp.options()
    if a.root == exp.ROOT:
        a.root = ROOT
    return a


def event(group):
    for t in sorted({p["p_start"] for p in group}):
        members = tuple(i for i, p in enumerate(group) if abs(p["p_start"] - t) < EPS)
        if len(members) >= 3:
            return members
    return ()


def cases(a, data):
    for c, w in data.items():
        if a.clients and str(c) not in a.clients.split(","):
            continue
        groups, _, _ = audit.read(
            exp.ROOT, f"sg_v12_{c}", "SA", w["rows"], exp.config(a, "SA")
        )
        for level in ("high", "low"):
            j = w["levels"].index(level, exp.WARM)
            group = groups[j]
            yield c, level, group, event(group)


def probe(a, c, level, group, members):
    ds = f"sg_batch_{c}_{level}"
    exp.sg.require_training_source(ds)
    spec = exp.config(a, "SA")
    gate = spec["phase_gate"]
    gate.pop("local_residual")
    gate["freeze_estimator"] = True
    plans = gate["hold_prefill_subset_once"] = []
    rows = []
    origin = group[0]["arrival"]
    for j, subset in enumerate([(), *actions(members), ()]):
        ids = [f"sg_batch_{j:02d}_{i:02d}" for i in range(len(group))]
        if subset:
            plans.append([[ids[i] for i in members], [ids[i] for i in subset]])
        for rid, p in zip(ids, group, strict=True):
            rows.append(
                {
                    "request_id": rid,
                    "arrival_s": round(p["arrival"] - origin + j * exp.PERIOD, 6),
                    "input_tokens": p["x"],
                    "output_tokens": p["y"],
                }
            )
    return ds, rows, spec


def simulate(a):
    data = exp.prepare(a)
    memory, _ = exp.rr.grid._derive_pd_memory_policy(
        exp.rr.BENCH / "configs/qwen3-4b-k4.json", a.root
    )
    work = sorted(
        cases(a, data), key=lambda r: -len(actions(r[3])) * sum(p["y"] for p in r[2])
    )
    jobs = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for case in work:
            ds, rows, spec = probe(a, *case)
            trace = exp.rr.lane_trace(a.root, ds, rows, 1.0)
            jobs[pool.submit(exp.run_one, a.root, memory, trace, ds, "A", spec)] = ds
        failed = []
        for i, f in enumerate(as_completed(jobs)):
            if f.exception() is None:
                print(i + 1, len(jobs), jobs[f], f.result()["elapsed_s"], flush=True)
            else:
                failed.append(jobs[f])
                print("FAILED", jobs[f], str(f.exception())[-600:], flush=True)
        if failed:
            raise RuntimeError(failed)


if __name__ == "__main__":
    simulate(options())
