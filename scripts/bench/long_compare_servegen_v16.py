"""Run the missing long-stream controls for frozen ServeGen actors."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import compare_servegen_v16 as study

rr, train, exp = study.rr, study.train, study.exp
PD, CO = study.PD, study.CO
ROOT = study.ROOT / "long"


def customers(a):
    return study.run.data(type(a)(**dict(vars(a), root=study.run.teacher.ROOT)))


def jobs(a):
    study.freeze(a)
    memory = rr.BENCH / "configs/qwen3-4b-k4.json"
    disagg, _ = rr.grid._derive_pd_memory_policy(memory, ROOT)
    for c, w in sorted(customers(a).items(), key=lambda pair: -pair[1]["mean_y"]):
        ds = f"sg_delay_{c}"
        trace = rr.lane_trace(ROOT, ds, w["rows"], 1.0)
        for sc in (PD, CO):
            args = rr.simulation_args(ROOT / sc, sc, disagg if sc == PD else memory)
            args.period_summary = {
                "seconds": exp.PERIOD,
                "size": exp.N,
                "groups": ["warm"] * exp.WARM + w["levels"][exp.WARM :],
            }
            for method in (*study.METHODS, study.CURRENT[sc]):
                if sc == PD and method not in ("fcfs", "sjf"):
                    continue
                spec = (
                    rr.grid._policy_spec(method, {})
                    if method in study.METHODS
                    else train.config(a, sc, "joint")
                )
                cell = {
                    "dataset": ds,
                    "scenario": sc,
                    "load": "mixed",
                    "scale": 1.0,
                    "policy": method,
                    "spec": spec,
                }
                yield (c, sc, method), w, (args, cell, trace)


def simulate(a):
    errors = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending = {pool.submit(rr.run_lane, *job): key for key, _, job in jobs(a)}
        for f in as_completed(pending):
            if f.exception() is not None:
                errors.append(pending[f])
                print("FAILED", pending[f], f.exception(), flush=True)
            else:
                print(pending[f], f.result()["elapsed_s"], flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    simulate(train.options())
