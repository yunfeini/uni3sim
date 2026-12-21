"""Check native dispatch of every frozen and sampled set."""

import json

import report_servegen_v31 as report
import servegen_v32 as run

from src.serving.schedule.policy import neural_rank as rank


def audit():
    rows = []
    for split in ("round1", "round2", "fresh", "validation"):
        for w in json.loads((run.root / split / "inputs.json").read_text()):
            for m in ("Explore",) if split.startswith("round") else ("BC", "V32"):
                model = json.loads(
                    (run.root / split / m / (w["name"] + ".json")).read_text()
                )
                for lane in range(w["q"]):
                    ds = w["name"] + f"_l{lane}"
                    path = (
                        run.root
                        / split
                        / f"k{w['k']}"
                        / "pd_disagg"
                        / ds
                        / "results"
                        / f"{ds}_s1_{m}.json"
                    )
                    pools = run.sim.rr.grid.policy_stats_by_pool(
                        json.loads(path.read_bytes())
                    )
                    for role in run.sim.roles:
                        cfg = {"model": model}
                        if m == "Explore":
                            cfg["sample_seed"] = w["seed"] * 10 + lane
                        cfg = rank.role_config(cfg, role)
                        rng = rank.generator(cfg)
                        for e in pools[role + "-0"]["phase_gate"]["trajectory"]:
                            rank.verify(e, cfg, rng)
                            menu = run.options(
                                e["x"], e["free"], role, e.get("available")
                            )
                            rows.append(
                                {
                                    "split": split,
                                    "method": m,
                                    "role": role,
                                    "ds": ds,
                                    "options": len(menu),
                                    "chosen": list(menu)[e["set_index"]],
                                }
                            )
    run.sim.write(run.root / "choices.csv", rows)


if __name__ == "__main__":
    report.report(run.root, ("UB", "V30", "BC", "V32"), 51)
    report.dispatch(run.root, "V32")
    audit()
