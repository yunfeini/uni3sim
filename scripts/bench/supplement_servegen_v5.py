"""Exploratory validation. Flip every remaining reachable baseline P decision."""

import argparse
from pathlib import Path

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
from report_servegen_v5 import analyze_pairs


def plan(root, primary):
    specs = {}
    kernel = cal.selection(root)["kernel"]
    for ctx, policies in primary.items():
        for d in (0, 1):
            n = len(policies[f"d{d}_-1"]["pools"]["prefill"]["trajectory"])
            for i in range(n):
                name = f"d{d}_{i}"
                if name in policies:
                    continue
                spec = sim.policy(
                    root, "interventions", sim.PD, f"d{d}_-1", ctx[0], 0, kernel
                )
                spec["phase_gate"]["cross_pool"]["flip"] = i
                specs[(*ctx, name)] = spec
    return specs


def supplement(root, workers):
    primary = credit.verified(root, "interventions")
    specs = plan(root, primary)
    cal.pin(root / "supplement_plan.json", [list(k) for k in sorted(specs)])
    blocks = cal.blocks(cal.prepare(root, "validation"))

    def provider(ds, level, start):
        b = blocks[ds]
        return b["rows"], 1.0, root / "prior.json", b["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        return specs.get((ds, scenario, 1, blocks[ds]["load"], name))

    if specs:
        contexts = sorted({(*k[:-1], 0) for k in specs})
        sim.run.phase.run_stage(
            root,
            "supplement",
            dict.fromkeys(sorted({k[-1] for k in specs})),
            workers,
            contexts=contexts,
            configure=configure,
            data_provider=provider,
        )
        additional = credit.verified(root, "supplement", extra_specs=specs)
        for ctx, branches in additional.items():
            for name, row in branches.items():
                if (
                    name in primary[ctx]
                    or row["signature"]
                    != primary[ctx][name.split("_")[0] + "_-1"]["signature"]
                ):
                    raise ValueError("unmatched supplementary branch")
                primary[ctx][name] = row
    rows = credit.events(primary)
    if len(rows) != sum(
        len(v[f"d{d}_-1"]["pools"]["prefill"]["trajectory"])
        for v in primary.values()
        for d in (0, 1)
    ):
        raise ValueError("missing reachable events")
    cal.pin(root / "exhaustive_events.json", rows)
    stats = analyze_pairs(root, "exhaustive", rows)
    stats["additional_runs"] = len(specs)
    cal.pin(root / "exhaustive.json", stats)
    sim.lock(root)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=cal.ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    supplement(args.root.resolve(), args.workers)
