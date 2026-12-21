"""Causal warm-up for paired UniBoost and V16 on external Q1 PD windows."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import compare_servegen_v16 as study

rr, train, exp = study.rr, study.train, study.exp
ROOT = study.ROOT / "warm"
SC = study.PD
OFFSET = 1500
WARM = 12


def jobs(a, *, offset=OFFSET, root=ROOT, blocks=None):
    current = study.external_spec(a)
    memory, _ = rr.grid._derive_pd_memory_policy(
        rr.BENCH / "configs/qwen3-4b-k4.json", root
    )
    if blocks is None:
        blocks = study.ext.external(a, offset)
    for ds in ("azure_full", "burstgpt3_full", "burstgpt2_full"):
        rows, _ = rr.grid._load_full_trace(
            rr.BENCH / "full_source_traces" / f"{ds}.csv", 4096, 8192
        )
        prefix = rows[offset - WARM : offset]
        block = blocks[ds]
        if {r["request_id"] for r in prefix} & {r["request_id"] for r in block}:
            raise ValueError("overlapping history")
        for load in ("low", "high"):
            scale = rr.grid.LOAD_SCALES[ds][load]
            setup = [dict(r, arrival_s=10.0 * i) for i, r in enumerate(prefix)]
            score = [
                dict(
                    r,
                    arrival_s=10.0 * WARM
                    + (r["arrival_s"] - block[0]["arrival_s"]) / scale,
                )
                for r in block
            ]
            label = ds + "_" + load
            trace = rr.lane_trace(root, label, setup + score, 1.0)
            args = rr.simulation_args(root / SC, SC, memory)
            args.period_summary = {
                "seconds": 10,
                "size": [1] * WARM + [len(score)],
                "groups": ["warm"] * WARM + ["test"],
            }
            for method, spec in [
                ("uniboost", rr.grid._policy_spec("uniboost", {})),
                (study.CURRENT[SC], current),
            ]:
                cell = {
                    "dataset": label,
                    "scenario": SC,
                    "load": load,
                    "scale": 1.0,
                    "policy": method,
                    "spec": spec,
                }
                yield (ds, load, method), prefix, block, (args, cell, trace)


def simulate(a):
    errors = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending = {pool.submit(rr.run_lane, *job): key for key, _, _, job in jobs(a)}
        for f in as_completed(pending):
            if f.exception():
                print("FAILED", pending[f], f.exception(), flush=True)
                errors.append(pending[f])
            else:
                print(pending[f], f.result()["elapsed_s"], flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    simulate(train.options())
