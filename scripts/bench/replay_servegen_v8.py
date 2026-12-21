"""Post-hoc single-action reversals on the original Q1 PD validation streams."""

import eval_servegen_v8 as ev
import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
import servegen_heads as heads
import servegen_v8 as study
import train_servegen_v8 as train
from pd_times import STAGES
from servegen_handoff import verified_times


def replay(root, source, previous, v7_dir, workers):
    train.lock(root, previous, v7_dir, final=True)
    windows = cal.prepare(source, "validation")
    expected = {
        (ds, sc, q, load, name): train.config(root, source, previous, sc, name)
        for ds, sc, q, load, _ in sim.grid(windows, "q1")
        for name in train.METHODS
    }
    original = credit.verify_grid(root, "q1", cal.blocks(windows), expected)
    plan = {}
    for (ds, sc, _, _), group in original.items():
        if sc != sim.PD:
            continue
        for role, pool in group["updated"]["pools"].items():
            for i, s in enumerate(pool["trajectory"]):
                if s["action"] != s["base_action"]:
                    plan[ds, f"{role}_{i}"] = (role, i)
                    plan[ds, "original"] = None

    def builder(ds, sc, name, index):
        if sc != sim.PD or (ds, name) not in plan:
            return None
        cfg = train.config(root, source, previous, sc, "updated", flip=plan[ds, name])
        cfg["phase_gate"]["audit_pd_times"] = True
        return cfg

    stage = "reversals"
    names = sorted({name for _, name in plan})
    groups = heads.run_grid(root, source, stage, "validation", names, builder, workers)
    times = {
        key: verified_times(records["0"][1])
        for key, records in ev.lanes(root / stage, names).items()
    }
    out = []
    for ctx, group in sorted(groups.items()):
        orig = group["original"]
        ref = original[ctx]["updated"]
        if orig["reward"] != ref["reward"] or orig["pools"] != ref["pools"]:
            raise ValueError("PD audit changed original trajectory")
        for name, alt in sorted(group.items()):
            if name == "original":
                continue
            role, i = plan[ctx[0], name]
            event = study.checked_event(orig, alt, i, role)
            s = event["state"]
            row = {
                "dataset": ctx[0],
                "role": role,
                "index": i,
                "changed_order": event["changed_order"],
                "changed_set": event["changed_set"],
                "pred_mean": s["prediction"][1],
                "pred_total": sum(s["prediction"][1:]),
                "gain": orig["reward"] - alt["reward"],
            }
            for k in ("e2e_mean_s", "e2e_p99_s", "output_token_throughput_per_s"):
                row[k] = orig["metrics"][k] - alt["metrics"][k]
            for part in STAGES:
                for suffix in ("mean", "tail"):
                    k = f"{part}_{suffix}_s"
                    row[k] = times[(*ctx, "original")][k] - times[(*ctx, name)][k]
            out.append(row)
    if len(out) != sum(flip is not None for flip in plan.values()):
        raise ValueError("incomplete reversal analysis")
    if out:
        cal.write(root / "q1_reversals.csv", out)
    train.lock(root, previous, v7_dir, final=True)


if __name__ == "__main__":
    replay(*study.options())
