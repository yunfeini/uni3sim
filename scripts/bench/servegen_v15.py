"""Paired V15 runs. Old development customers and a disjoint short-output cohort."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import audit_servegen_v14 as old

exp = old.exp
ROOT = old.t.ROOT.with_name("servegen_v15")
NEW = ((107, 1156800), (153, 1170600), (67, 503400), (98, 1184400))


def options():
    a = exp.options()
    if a.root == exp.ROOT:
        a.root = ROOT
    return a


def previous(a):
    return type(a)(**dict(vars(a), root=old.t.ROOT))


def data(a):
    exp.old.sim.lock(a.source)
    v14 = old.live.additional(previous(a))
    used = set(v14) | {
        r[1]
        for split in [exp.entries(), exp.cal.manifest(), exp.sg.WINDOWS]
        for g in split.values()
        for r in g
    }
    for v in (8, 9):
        rows = json.loads(
            Path(__file__).with_name(f"servegen_windows_v{v}.json").read_text()
        )
        for g in rows.values() if isinstance(rows, dict) else [rows]:
            used.update(r[1] for r in g)
    new = {c: exp.stream("holdout", "m-large", c, t) for c, t in NEW}
    if used.intersection(new) or len(new) != len(NEW):
        raise ValueError("overlap")
    exp.cal.pin(a.root / "holdout.json", new)
    return {**v14, **new}


def stream(a, c, w, method):
    spec = exp.config(a, "UB" if method == "UB" else "SA")
    ds = f"sg_release_{c}"
    exp.sg.require_training_source(ds)
    if method not in ("SA", "UB"):
        profile = json.loads((a.root / "profiles.json").read_text())[str(c)]
        if method == "v14":
            cfg = {
                "model": json.loads((old.t.ROOT / "teacher.json").read_text()),
                "profile": profile,
            }
        else:
            spec["phase_gate"]["release_feedback"] = True
            cfg = {
                "model": json.loads((a.root / f"{method}.json").read_text()),
                "profile": profile,
            }
        spec["phase_gate"]["subset_actor"] = {"wait": cfg}
    return ds, w["rows"], spec


def run(a):
    methods = a.methods.split(",")
    if not set(methods) <= {
        "SA",
        "UB",
        "v14",
        "release",
        "full_pre",
        "bounded",
        "capacity",
        "full_pg",
        "base_pre",
        "base_pg",
    }:
        raise ValueError(
            "specify --methods SA,UB,v14,release,full_pre,bounded or an ablation"
        )
    work = []
    for c, w in data(a).items():
        if w["split"] == "online" or a.clients and str(c) not in a.clients.split(","):
            continue
        for m in methods:
            if m in ("UB", "SA", "v14") and w["split"] != "holdout":
                continue
            work.append((c, w, m))
    launch(a, work, stream)


def launch(a, work, make_stream, *, min_updates=exp.WINDOWS - 1):
    jobs = {}
    roots = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for c, w, m in sorted(work, key=lambda v: -v[1]["mean_y"]):
            root = a.root / m
            if m not in roots:
                roots[m], _ = exp.rr.grid._derive_pd_memory_policy(
                    exp.rr.BENCH / "configs/qwen3-4b-k4.json", root
                )
            ds, rows, spec = make_stream(a, c, w, m)
            trace = exp.rr.lane_trace(root, ds, rows, 1.0)
            jobs[
                pool.submit(
                    exp.run_one,
                    root,
                    roots[m],
                    trace,
                    ds,
                    m,
                    spec,
                    min_updates=min_updates,
                )
            ] = c, m
        errors = []
        for f in as_completed(jobs):
            if f.exception() is None:
                print(jobs[f], f.result()["elapsed_s"], flush=True)
            else:
                errors.append(jobs[f])
                print("FAILED", jobs[f], str(f.exception())[-600:], flush=True)
        if errors:
            raise RuntimeError(errors)


if __name__ == "__main__":
    run(options())
