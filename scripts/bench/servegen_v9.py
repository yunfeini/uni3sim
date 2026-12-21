"""Stratified two-action rollouts on V8 training streams only."""

import argparse
from pathlib import Path

import eval_servegen_actor as v7
import servegen_calibration as cal
import servegen_credit as credit
import servegen_heads as heads
import servegen_v8 as prev
import train_servegen_v8 as train
from residual_actor import changes_admission

ROOT = prev.ROOT.with_name("servegen_v9")
ROLES = ("decode", "colocated")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name, path in (
        ("root", ROOT),
        ("v8", prev.ROOT),
        ("v7", prev.study.ROOT),
        ("v6", heads.ROOT),
        ("source", cal.ROOT),
    ):
        p.add_argument("--" + name, type=Path, default=path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--stages", nargs="+")
    a = p.parse_args()
    for key in ("root", "v8", "v7", "v6", "source"):
        setattr(a, key, getattr(a, key).resolve())
    return a


def check(a):
    v7.check_lock(a.v7, a.source, a.v6)
    train.lock(a.v8, a.v6, a.v7)
    train.lock(a.v8, a.v6, a.v7, final=True)


def sample(steps):
    """Within each third prefer a contested slot, then a different admission type."""
    n = len(steps)
    for j in range(3):
        lo, hi = j * n // 3, (j + 1) * n // 3
        rest = list(range(lo, hi))
        for rank in range(min(2, len(rest))):
            target = (lo + hi - 1) / 2
            if rank == 0:
                i = min(
                    rest,
                    key=lambda k: (
                        not changes_admission(steps[k]["items"]),
                        abs(k - target),
                    ),
                )
            else:
                i = min(
                    rest,
                    key=lambda k: (
                        changes_admission(steps[k]["items"]) == first,
                        -abs(k - picked),
                    ),
                )
            first = changes_admission(steps[i]["items"])
            picked = i
            rest.remove(i)
            yield i, j, rank


def collect(a):
    check(a)
    windows = train.windows(a.v8, "online")
    blocks = cal.blocks(windows)

    def cfg(ds, sc, flip=None):
        return train.config(
            a.v8,
            a.source,
            a.v6,
            sc,
            "sets",
            seed=18800 + list(blocks).index(ds),
            flip=flip,
        )

    specs = {
        (ds, sc, q, l, "base"): cfg(ds, sc)
        for ds, sc, q, l, _ in train.sim.grid(windows, "online")
    }
    base = credit.verify_grid(a.v8, "online_base", blocks, specs)
    old = {
        (r["dataset"], r["role"], r["index"]): r
        for r in train.rows(a.v8, a.source, "online")
    }
    plan = {}
    for ctx, g in base.items():
        role = "decode" if ctx[1] == train.sim.PD else "colocated"
        for i, third, rank in sample(g["base"]["pools"][role]["trajectory"]):
            plan[ctx, i] = (role, third, rank)
    todo = {
        (ctx[0], ctx[1], f"{role}_{i}"): (role, i)
        for (ctx, i), (role, j, k) in plan.items()
        if (ctx[0], role, i) not in old
    }

    def builder(ds, sc, name, index):
        if (ds, sc, name) in todo:
            return cfg(ds, sc, todo[ds, sc, name])

    print("selected", len(plan), "new", len(todo))
    runs = heads.run_grid(
        a.root,
        a.source,
        "strata",
        "online",
        sorted({k[2] for k in todo}),
        builder,
        a.workers,
        windows=windows,
    )
    out = []
    for (ctx, i), (role, third, rank) in sorted(plan.items()):
        orig = base[ctx]["base"]
        event = old.get((ctx[0], role, i))
        if event is None:
            alt = runs[ctx][f"{role}_{i}"]
            event = {
                "dataset": ctx[0],
                "load": ctx[3],
                "role": role,
                **prev.checked_event(orig, alt, i, role),
            }
        if (
            event["state"] != orig["pools"][role]["trajectory"][i]
            or event["reward"] != orig["reward"]
        ):
            raise ValueError("training trajectory drift")
        out.append({**event, "third": third, "rank": rank})
    check(a)
    cal.pin(a.root / "strata.json", out)


if __name__ == "__main__":
    collect(options())
