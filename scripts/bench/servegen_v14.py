"""Enumerate waiting until a later competition, then release a shortest prefix."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import servegen_v13 as prev

exp, audit = prev.exp, prev.audit
ROOT = exp.ROOT.with_name("servegen_v14")
WAIT = (-1, 0)


def options():
    a = exp.options()
    if a.root == exp.ROOT:
        a.root = ROOT
    return a


def events(group):
    result = []
    for t in sorted({p["p_start"] for p in group}):
        members = tuple(
            i for i, p in enumerate(group) if abs(p["p_start"] - t) < prev.EPS
        )
        if len(members) > 1:
            result.append(members)
    return result


def plans(group):
    reused = prev.event(group)
    return [
        WAIT,
        *[
            (idx, n)
            for idx, m in enumerate(events(group))
            if m != reused
            for n in range(1, len(m))
        ],
        WAIT,
    ]


def probe(a, c, level, group):
    ds = f"sg_wait_{c}_{level}"
    exp.sg.require_training_source(ds)
    spec = exp.config(a, "SA")
    gate = spec["phase_gate"]
    gate.pop("local_residual")
    gate["freeze_estimator"] = True
    arms = plans(group)
    gate["subset_actor"] = {"wait": {"plans": arms}}
    rows = []
    for j in range(len(arms)):
        for i, p in enumerate(group):
            rows.append(
                {
                    "request_id": f"sg_wait_{j:02d}_{i:02d}",
                    "arrival_s": round(
                        p["arrival"] - group[0]["arrival"] + j * exp.PERIOD, 6
                    ),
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
        prev.cases(a, data), key=lambda r: -len(plans(r[2])) * sum(p["y"] for p in r[2])
    )
    jobs = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for c, l, g, _ in work:
            ds, rows, spec = probe(a, c, l, g)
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
