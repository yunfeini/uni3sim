"""Fresh ServeGen clients, online adaptation rollouts and long paired evaluation."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import servegen_v14 as trial

exp = trial.exp
FRESH = (
    ("m-large", 34, 1047000),
    ("m-large", 138, 919800),
    ("m-large", 139, 60600),
    ("m-large", 123, 864600),
    ("m-large", 70, 582000),
)
ONLINE = tuple(r[:3] for r in exp.cal.manifest()["online"])


def additional(a):
    used = {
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
    if any(c in used for _, c, _ in FRESH) or len({c for _, c, _ in FRESH}) != len(
        FRESH
    ):
        raise ValueError("overlap")
    data = {
        c: exp.stream(split, m, c, t)
        for split, entries in [("online", ONLINE), ("fresh", FRESH)]
        for m, c, t in entries
    }
    exp.cal.pin(a.root / "extra_streams.json", data)
    return data


def stream(a, c, w, method):
    spec = exp.config(a, "UB" if method == "UB" else "SA")
    ds = f"sg_longwait_{c}"
    exp.sg.require_training_source(ds)
    if method in ("rollout", "ppo", "teacher"):
        cfg = policy(a, c, method)
        spec["phase_gate"]["subset_actor"] = {"wait": cfg}
    elif method == "width":
        spec["phase_gate"]["subset_actor"] = {
            "profile": json.loads((a.root / "profiles.json").read_text())[str(c)],
            "model": json.loads((trial.prev.ROOT / "width.json").read_text()),
        }
    return ds, w["rows"], spec


def policy(a, c, method):
    file = a.root / ("ppo.json" if method == "ppo" else "teacher.json")
    cfg = {
        "model": json.loads(file.read_text()),
        "profile": json.loads((a.root / "profiles.json").read_text())[str(c)],
    }
    if method == "rollout":
        cfg["seed"] = 14000 + c
    return cfg


def simulate(a):
    exp.old.sim.lock(a.source)
    data = additional(a)
    methods = a.methods.split(",")
    if not set(methods) <= {"SA", "UB", "teacher", "ppo", "rollout", "width"}:
        raise ValueError("specify --methods SA,UB,width or rollout or teacher,ppo")
    work = []
    for m in methods:
        for c, w in data.items():
            if (
                (a.clients and str(c) not in a.clients.split(","))
                or (w["split"] == "online" and m not in ("SA", "rollout"))
                or (w["split"] == "fresh" and m == "rollout")
            ):
                continue
            work.append((c, w, m))
    jobs = {}
    roots = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for c, w, m in sorted(work, key=lambda t: -t[1]["mean_y"]):
            root = a.root / m
            if root not in roots:
                roots[root], _ = exp.rr.grid._derive_pd_memory_policy(
                    exp.rr.BENCH / "configs/qwen3-4b-k4.json", root
                )
            ds, rows, spec = stream(a, c, w, m)
            trace = exp.rr.lane_trace(root, ds, rows, 1.0)
            jobs[pool.submit(exp.run_one, root, roots[root], trace, ds, m, spec)] = (
                c,
                m,
            )
        failed = []
        for f in as_completed(jobs):
            if f.exception() is None:
                print(jobs[f], f.result()["elapsed_s"], flush=True)
            else:
                failed.append(jobs[f])
                print("FAILED", jobs[f], str(f.exception())[-600:], flush=True)
        if failed:
            raise RuntimeError(failed)


if __name__ == "__main__":
    simulate(trial.options())
