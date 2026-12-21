"""Verify each reconstructed global stream using the same precision as the trace CLI."""

import csv
import math
from collections import defaultdict

import sweep_pd_queues as run


def check():
    plan = []
    paired = {}
    for k in run.LIMITS:
        groups = defaultdict(list)
        for ds, q, i, load, scale, delay, lane in run.streams(k):
            for r in lane:
                t = round(r["arrival_s"] - lane[0]["arrival_s"], 6) / scale + delay
                groups[ds, q, load, scale].append(
                    (r["request_id"], t, r["output_tokens"])
                )
        for (ds, q, load, scale), rows in groups.items():
            rows.sort()
            assert len(rows) == len({r[0] for r in rows}) == 144
            for rid, t, _ in rows:
                ref = paired.setdefault((ds, q * k, load, rid), t)
                assert math.isclose(ref, t, abs_tol=1e-5)
            observed = sum(r[2] for r in rows) / (
                max(r[1] for r in rows) - min(r[1] for r in rows)
            )
            target = run.CAP[ds] / 4 * q * k * run.LOADS[load]
            assert math.isclose(observed, target, rel_tol=1e-4)
            plan.append(
                {
                    "source": ds,
                    "Q": q,
                    "K": k,
                    "load": load,
                    "rho": run.LOADS[load],
                    "target_output_tps": target,
                    "actual_output_tps": observed,
                    "scale": scale,
                    "per_slot_tps": target / (q * k),
                }
            )
    assert len(plan) == 81
    return plan


if __name__ == "__main__":
    plan = check()
    run.ROOT.mkdir(exist_ok=True, parents=True)
    with (run.ROOT / "load_plan.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=plan[0])
        writer.writeheader()
        writer.writerows(plan)
