"""Matched ServeGen validation with greedy action replay on all roles and lanes."""

import eval_servegen_v9 as ev
import reference_servegen_v9 as ref
import servegen_calibration as cal
import train_servegen_v10 as train
from compare_replicas import merge
from report_phase_study import contrasts


def validation(a, q):
    train.lock(a)
    w, refs = ev.references(train.previous(a), f"new_q{q}")
    v9 = ev.ev.lanes(a.v9 / f"new_q{q}_risk", ["risk"])
    contexts = [(ds, sc, q, l) for ds, sc, _, l, _ in ref.sim.grid(w, "validation")]
    configs = {
        (sc, m): train.config(a, sc, m)
        for sc in (ref.sim.CO, ref.sim.PD)
        for m in ("risk", "updated", *train.METHODS)
    }
    policies = {k: ev.gates(cfg, k[0]) for k, cfg in configs.items()}
    sigs = {}
    available = {}
    rows = []

    def add(ctx, name, source, records, own):
        if name != "split_ppo":
            steps = ev.replay(policies[ctx[1], name], records, own=own)
            if steps is None:
                return False
        row, sig = merge((*ctx, source), records)
        if sigs.setdefault(ctx, sig) != sig or row["completed_requests"] != 24:
            raise ValueError("unpaired validation")
        rows.append({**row, "policy": name, "trajectory_source": source})
        return True

    for ctx in contexts:
        for m in ref.BASE:
            add(ctx, m, m, refs[(*ctx, m)], True)
        rec = refs[(*ctx, "updated")]
        available[ctx] = {"updated": rec}
        if (*ctx, "risk") in v9:
            rec = v9[(*ctx, "risk")]
            add(ctx, "risk", "risk", rec, True)
            available[ctx]["risk"] = rec
        elif not add(ctx, "risk", "updated", rec, False):
            raise ValueError("missing V9 branch")
    for m in ("joint", "plain"):
        need = set()
        for ctx in contexts:
            if not any(add(ctx, m, src, r, False) for src, r in available[ctx].items()):
                need.add(ctx)
        keys = {(ds, sc) for ds, sc, _, _ in need}

        def builder(ds, sc, name, keys=keys):
            return configs[sc, name] if (ds, sc) in keys else None

        print("validation", q, m, len(need), "new contexts")
        if not need:
            continue
        runs = ref.grid(a, f"validation_q{q}_{m}", w, q, [m], builder)
        if set(runs) != {(*ctx, m) for ctx in need}:
            raise ValueError("invalid branches")
        for ctx in sorted(need):
            rec = runs[(*ctx, m)]
            add(ctx, m, m, rec, True)
            available[ctx][m] = rec
    if len(rows) != 120:
        raise ValueError("incomplete ServeGen validation")
    effects = contrasts(
        rows, [("joint", m) for m in ("plain", "risk", "updated", "split_ppo")]
    )
    cal.write(a.root / f"validation_q{q}.csv", rows)
    cal.write(a.root / f"validation_q{q}_effects.csv", effects)
    train.lock(a)


if __name__ == "__main__":
    args = train.options()
    for count in (1, 2):
        validation(args, count)
