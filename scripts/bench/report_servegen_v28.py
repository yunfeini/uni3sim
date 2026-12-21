"""Re-audit PPO events, frozen trajectories, common metrics and preserved V27 Azure evidence."""

import hashlib
import json

import numpy as np
import report_servegen_v25 as old
import servegen_v28 as study
import validate_servegen_v26 as prior

sim = study.prev
root = study.root
read = old.read


def audit():
    archive = sim.ROOT / "azure_snapshot"
    for line in (archive / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if hashlib.sha256((archive / name).read_bytes()).hexdigest() != sha:
            raise ValueError("changed Azure evidence")
    if (archive / "final.json").read_bytes() != (sim.ROOT / "final.json").read_bytes():
        raise ValueError("V27 checkpoint drift")
    updates = read(root / "updates.csv")
    if (
        len(updates) != 16
        or (root / "final.json").read_bytes() != (root / "v28_3.json").read_bytes()
    ):
        raise ValueError("missing updates")
    for step in range(4):
        a, data = sim.prev.grid(step)
        for m in ("v28", "v28_free"):
            method = m if step else "v28"
            checkpoint = root / (f"{m}_{step - 1}.json" if step else "teacher.json")
            if checkpoint.read_bytes() != (a.root / method / "actor.json").read_bytes():
                raise ValueError("checkpoint mismatch")
            events = [
                e for *_, ev in sim.sim.episodes(a, data, method, True) for e in ev
            ]
            for role in study.roles:
                (row,) = [
                    r
                    for r in updates
                    if r["role"] == role and r["method"] == m and int(r["step"]) == step
                ]
                local = [e for e in events if e["role"] == role]
                if (
                    len(local) != int(row["events"])
                    or sum(e["action"] for e in local) != int(row["changes"])
                    or not min(float(row[k]) for k in ("delta", "entropy", "anchor_kl"))
                    > 0
                ):
                    raise ValueError("invalid PPO evidence")


def report():
    rows = []
    for split, n in (("validation", 8), ("stress", 6)):
        data = read(root / (split + ".csv"))
        for m in ("UB", "v25", "v27", "v28", "v28_free", "v28_bc"):
            group = [r for r in data if r["method"] == m]
            if len(group) != n or len({(r["client"], r["window"]) for r in group}) != n:
                raise ValueError("incomplete panel")
            rows.append(old.summarize(group, m, split))
    details = []
    for offset, base, previous, current in (
        (
            "1500",
            sim.prev.parent.ROOT / "external_test",
            sim.ROOT / "old",
            root / "old",
        ),
        ("1800", sim.ROOT / "fresh/V25", sim.ROOT / "fresh/V27", root / "fresh/V28"),
    ):
        baseline = {}
        files = list((current / "external").glob("**/results/*_V28.json"))
        if (
            len(files) != 6
            or (current / "actor.json").read_bytes()
            != (root / "final.json").read_bytes()
        ):
            raise ValueError("missing external evidence")
        for path in files:
            pools = sim.sim.old.audit.rr.grid.policy_stats_by_pool(
                json.loads(path.read_text())
            )
            for role in study.roles:
                prior.audit_history(
                    [
                        dict(e, role=role)
                        for e in pools[role + "-0"]["phase_gate"]["trajectory"]
                    ]
                )
        for m, folder in (("V25", base), ("V27", previous), ("V28", current)):
            data = read(folder / "external.csv")
            if len(data) != 6 or len({(r["source"], r["load"]) for r in data}) != 6:
                raise ValueError("incomplete external")
            for r in data:
                if r["slice"] != offset or r["method"] != m:
                    raise ValueError("mismatched test")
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
                    np.testing.assert_allclose(baseline[key], ref, atol=1e-8, rtol=1e-9)
                details.append(r)
            rows.append(old.summarize(data, m, offset))
    for m in ("V25", "V27", "V28"):
        data = [r for r in details if r["method"] == m]
        for name in ("azure", "burstgpt2", "burstgpt3", "all"):
            group = [r for r in data if name == "all" or r["source"] == name + "_full"]
            rows.append(old.summarize(group, m, name))
    sim.write(root / "comparison.csv", details)
    sim.write(root / "summary.csv", rows)


if __name__ == "__main__":
    audit()
    report()
