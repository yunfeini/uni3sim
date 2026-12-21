"""Independent joint forecasts on frozen ServeGen V9 two-action probes."""

import json

import eval_servegen_v9 as ev
import numpy as np
import probe_servegen_v9 as probe
import reference_servegen_v9 as ref
import servegen_calibration as cal
import servegen_credit as credit
import train_servegen_v10 as train
from residual_actor import RISK_COSTS
from servegen_v8 import checked_event


def check(a):
    train.lock(a)
    w = ref.fresh(a.v9)
    blocks = cal.blocks(w)
    specs = {
        (ds, sc, q, l, m): ref.prev.config(a.v8, a.source, a.v6, sc, m)
        for ds, sc, q, l, _ in ref.sim.grid(w, "validation")
        for m in ref.BASE
    }
    base = credit.verify_grid(a.v9, "reference_q1", blocks, specs)
    plan = {}
    branches = {}
    for ctx, g in base.items():
        sc = ctx[1]
        role = "decode" if sc == ref.sim.PD else "colocated"
        i = probe.middle(g["updated"]["pools"][role]["trajectory"])
        if i is not None:
            plan[ctx] = role, i
            branches[(*ctx, "flip")] = ref.prev.config(
                a.v8, a.source, a.v6, sc, "updated", flip=(role, i)
            )
    alt = credit.verify_grid(a.v9, "probe", blocks, branches)
    data = []
    for ctx, (role, i) in sorted(plan.items()):
        orig = base[ctx]["updated"]
        flip = alt[ctx]["flip"]
        s = checked_event(orig, flip, i, role)["state"]
        actor = ev.gates(train.config(a, ctx[1], "joint"), ctx[1])[role].residual
        info = {}
        pick, _, _ = actor.decide(
            s["features"], s["items"], s["base_action"], audit=info
        )
        sign = 1 if s["base_action"] == s["action"] else -1
        loss = np.array(
            [
                sign * k * (flip["metrics"][m] - orig["metrics"][m])
                for k, m in (
                    (1000, "e2e_mean_s"),
                    (1000, "e2e_p99_s"),
                    (-1, "output_token_throughput_per_s"),
                )
            ]
        )
        code = int((loss > train.THRESHOLDS) @ [1, 2, 4])
        data.append(
            {
                "dataset": ctx[0],
                "role": role,
                "index": i,
                "label": code,
                "mean_ms": loss[0],
                "p99_ms": loss[1],
                "throughput_loss": loss[2],
                "override": int(pick != s["base_action"]),
                **{f"p{j}": p for j, p in enumerate(info["joint_probabilities"])},
            }
        )
    stats = json.loads((a.root / "training.json").read_text())
    report = []
    for role in ("decode", "colocated"):
        rows = [r for r in data if r["role"] == role]
        probs = np.array([[r[f"p{i}"] for i in range(8)] for r in rows])
        observed = RISK_COSTS[[r["label"] for r in rows]]
        prior = np.array(stats[role]["harm"]) / stats[role]["n"]
        brier = ((probs @ RISK_COSTS - observed) ** 2).mean(0)
        null = ((prior - observed) ** 2).mean(0)
        for i, k in enumerate(("mean", "tail", "throughput", "multiple")):
            report.append(
                {
                    "role": role,
                    "risk": k,
                    "n": len(rows),
                    "observed": int(observed[:, i].sum()),
                    "brier": brier[i],
                    "prior_brier": null[i],
                }
            )
    cal.write(a.root / "probe.csv", data)
    cal.write(a.root / "probe_effects.csv", report)
    train.lock(a)


if __name__ == "__main__":
    check(train.options())
