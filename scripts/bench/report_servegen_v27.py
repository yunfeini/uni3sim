"""Audit matched cohorts, held-out predictions and training evidence."""

import json

import numpy as np
import report_servegen_v25 as old
import servegen_v27 as study
import validate_servegen_v26 as prior

root = study.ROOT


def bounds():
    from train_servegen_v27 import contrasts

    data = read(root / "teacher_cells.csv")
    groups = {}
    for r in data:
        if int(r["window"]) > 0 and r["method"] in study.MENU:
            groups.setdefault((r["client"], r["window"]), {})[r["method"]] = r
    output = []
    for key in ("utility", *(m + "_pct" for m in old.metrics)):
        sign = 1 if key in ("utility", "out_tps_pct") else -1
        cells = [
            {m: sign * float(row[key]) for m, row in cell.items()}
            for cell in groups.values()
        ]
        fixed = {m: np.mean([c[m] for c in cells]) for m in study.MENU}
        stats = [contrasts(c) for c in cells]
        output.append(
            {
                "metric": key,
                "best_fixed": max(fixed, key=fixed.get),
                "fixed_gain": max(fixed.values()),
                "oracle_gain": np.mean([max(c.values()) for c in cells]),
                "p_flips": sum(c["p_flip"] for c in stats),
                "d_flips": sum(c["d_flip"] for c in stats),
                "interaction_max": max(abs(c["interaction"]) for c in stats),
            }
        )
    study.write(root / "bounds.csv", output)


read = old.read


def diagnostics():
    data = json.loads((root / "probes_3.json").read_text())
    output = []
    for group in ("all", "first", "middle", "late", "prefill", "decode"):
        rows = [
            r for r in data if r["step"] and group in ("all", r["stratum"], r["role"])
        ]
        truth = np.array([r["target"] for r in rows])
        pred = np.array([r["prediction"] for r in rows])
        for i, metric in enumerate(("e2e", "p99", "out_tps", "ttft", "repeat")):
            output.append(
                {
                    "group": group,
                    "metric": metric,
                    "n": len(rows),
                    "nonzero": int((abs(truth[:, i]) > 1e-8).sum()),
                    "zero": abs(truth[:, i]).mean(),
                    "ridge": abs(truth[:, i] - pred[:, i]).mean(),
                }
            )
    study.write(root / "diagnostics.csv", output)


def check_training():
    updates = read(root / "updates.csv")
    if len(updates) != 16:
        raise ValueError("incomplete updates")
    for step in range(4):
        a, data = study.prev.grid(step)
        for method in ("v27", "v27_plain"):
            ev = [
                e
                for *_, events in study.sim.episodes(a, data, method, True)
                for e in events
            ]
            for role in study.ROLES:
                (r,) = [
                    u
                    for u in updates
                    if int(u["step"]) == step
                    and u["role"] == role
                    and u["method"] == method
                ]
                local = [e for e in ev if e["role"] == role]
                if (
                    len(local) != int(r["events"])
                    or sum(e["action"] for e in local) != int(r["changes"])
                    or not float(r["delta"]) > 0
                    or not float(r["entropy"]) > 0
                ):
                    raise ValueError("invalid exploration")


def summarize():
    rows = []
    for split, n in (("validation", 8), ("stress", 6)):
        data = read(root / (split + ".csv"))
        for m in dict.fromkeys(r["method"] for r in data):
            group = [r for r in data if r["method"] == m]
            if len(group) != n or len({(r["client"], r["window"]) for r in group}) != n:
                raise ValueError("incomplete validation")
            rows.append(old.summarize(group, m, split))
    for split, base, current in (
        ("1500", study.prev.parent.ROOT / "external_test", root / "old"),
        ("1800", root / "fresh/V25", root / "fresh/V27"),
    ):
        baseline = {}
        files = list((current / "external").glob("**/results/*_V27.json"))
        if len(files) != 6:
            raise ValueError("missing external trajectories")
        for path in files:
            pools = study.sim.old.audit.rr.grid.policy_stats_by_pool(
                json.loads(path.read_text())
            )
            for role in study.ROLES:
                prior.audit_history(
                    [
                        dict(e, role=role)
                        for e in pools[role + "-0"]["phase_gate"]["trajectory"]
                    ]
                )
        for m, folder in (("V25", base), ("V27", current)):
            data = read(folder / "external.csv")
            if len(data) != 6:
                raise ValueError("incomplete test")
            for r in data:
                key = tuple(
                    r[k] for k in ("source", "load", "slice", "queues", "scale", "n")
                )
                ref = [
                    float(r[k if k == "out_tps" else k + "_ms"])
                    / (1 + float(r[k + "_pct"]) / 100)
                    for k in old.metrics
                ]
                if m == "V25":
                    baseline[key] = ref
                else:
                    np.testing.assert_allclose(
                        baseline.pop(key), ref, atol=1e-8, rtol=1e-9
                    )
            rows.append(old.summarize(data, m, split))
    study.write(root / "summary.csv", rows)


if __name__ == "__main__":
    bounds()
    diagnostics()
    check_training()
    summarize()
