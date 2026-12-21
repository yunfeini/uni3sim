"""Independent V9 harm calibration check on paired new-client V8 continuations."""

import json

import eval_servegen_v9 as ev
import reference_servegen_v9 as ref
import servegen_calibration as cal
import servegen_credit as credit
import servegen_heads as heads
import servegen_v9 as study
import train_servegen_v9 as train
from residual_actor import changes_admission
from servegen_v8 import checked_event


def middle(trace):
    ids = [i for i, s in enumerate(trace) if changes_admission(s["items"])]
    return ids[len(ids) // 2] if ids else None


def check(a):
    train.lock(a)
    w = ref.fresh(a.root)
    specs = {
        (ds, sc, q, l, m): ref.prev.config(a.v8, a.source, a.v6, sc, m)
        for ds, sc, q, l, _ in ref.sim.grid(w, "validation")
        for m in ref.BASE
    }
    base = credit.verify_grid(a.root, "reference_q1", cal.blocks(w), specs)
    plan = {}
    for (ds, sc, q, l), group in base.items():
        role = "decode" if sc == ref.sim.PD else "colocated"
        i = middle(group["updated"]["pools"][role]["trajectory"])
        if i is not None:
            plan[ds, sc] = (role, i)

    def build(ds, sc, name, index):
        if (ds, sc) in plan:
            return ref.prev.config(
                a.v8, a.source, a.v6, sc, "updated", flip=plan[ds, sc]
            )

    runs = heads.run_grid(
        a.root, a.source, "probe", "validation", ["flip"], build, a.workers, windows=w
    )
    results = []
    for ctx, g in sorted(runs.items()):
        ds, sc, _, load = ctx
        orig, alt = base[ctx]["updated"], g["flip"]
        role, i = plan[ds, sc]
        event = checked_event(orig, alt, i, role)
        s = event["state"]
        actor = ev.gates(train.config(a, sc, "risk"), sc)[role].residual
        info = {}
        pick, _, _ = actor.decide(
            s["features"], s["items"], s["base_action"], audit=info
        )
        sign = 1 if s["base_action"] == s["action"] else -1
        ms = (
            1000 * sign * (alt["metrics"]["e2e_mean_s"] - orig["metrics"]["e2e_mean_s"])
        )
        gain = sign * (alt["reward"] - orig["reward"])
        if abs(gain - (1 - 2 * s["base_action"]) * event["delta_shortest"]) > 1e-8:
            raise ValueError("reversed label")
        results.append(
            {
                "dataset": ds,
                "role": role,
                "load": load,
                "index": i,
                "predicted": info["harm_probability"],
                "actual_change": event["changed_set"],
                "delta_ms": ms,
                "harm": int(ms > 1.0),
                "gain": gain,
                "v9_override": int(pick != s["base_action"]),
            }
        )
    if len(results) != len(plan):
        raise ValueError("incomplete probe")
    cal.write(a.root / "new_probe.csv", results)
    stats = json.loads((a.root / "training.json").read_text())
    for role in study.ROLES:
        prior = stats[role]["risk"]["harm"] / stats[role]["risk"]["n"]
        r = [s for s in results if s["role"] == role]
        if r:
            print(
                role,
                len(r),
                sum(s["harm"] for s in r),
                "predicted Brier",
                sum((s["predicted"] - s["harm"]) ** 2 for s in r) / len(r),
                "prior Brier",
                sum((prior - s["harm"]) ** 2 for s in r) / len(r),
            )
    train.lock(a)


if __name__ == "__main__":
    check(study.options())
