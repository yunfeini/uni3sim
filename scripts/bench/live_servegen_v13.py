"""Collect exact native observations, or run a frozen subset policy."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import servegen_v13 as trial

exp = trial.exp


def stream(a, c, w, deploy=None):
    ds = f"sg_live_{c}"
    exp.sg.require_training_source(ds)
    spec = exp.config(a, "SA")
    gate = spec["phase_gate"]
    if deploy is None:
        rows = []
        gate.pop("local_residual")
        gate["freeze_estimator"] = True
        gate["subset_actor"] = {}
        for k, level in enumerate(("high", "low")):
            j = w["levels"].index(level, exp.WARM)
            for r in w["rows"][j * exp.N : (j + 1) * exp.N]:
                rows.append(
                    dict(r, arrival_s=round(r["arrival_s"] + (k - j) * exp.PERIOD, 6))
                )
    else:
        rows = w["rows"]
        gate["subset_actor"] = deploy
    return ds, rows, spec


def observe_root(a, c):
    root = a.root / "observe"
    ds = f"sg_live_{c}"
    path = root / exp.PD / ds / "results" / f"{ds}_s1_A.json"
    if (
        path.exists()
        and "subset_events"
        not in exp.rr.grid.policy_stats_by_pool(json.loads(path.read_text()))[
            "prefill-0"
        ]["phase_gate"]
    ):
        return a.root / "observations"
    return root


def simulate(a):
    data = exp.prepare(a)
    live = a.methods in ("live", "width")
    memories = {}
    jobs = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for c, w in sorted(data.items(), key=lambda p: -p[1]["mean_y"]):
            if (
                a.clients
                and str(c) not in a.clients.split(",")
                or live
                and w["split"] != "validation"
            ):
                continue
            deploy = (
                json.loads((a.root / "frozen.json").read_text())["policies"][str(c)]
                if live
                else None
            )
            if a.methods == "width":
                deploy["model"] = json.loads((a.root / "width.json").read_text())
            root = a.root / a.methods if live else observe_root(a, c)
            if root not in memories:
                memories[root], _ = exp.rr.grid._derive_pd_memory_policy(
                    exp.rr.BENCH / "configs/qwen3-4b-k4.json", root
                )
            memory = memories[root]
            ds, rows, spec = stream(a, c, w, deploy)
            trace = exp.rr.lane_trace(root, ds, rows, 1.0)
            jobs[pool.submit(exp.run_one, root, memory, trace, ds, "A", spec)] = ds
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
