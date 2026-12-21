"""Ex-post policy-selection ceilings on already executed, fully drained paths."""

from itertools import product

import numpy as np
import servegen_v15 as run

audit = run.old.audit
bound = run.old.bound


def ceiling(bank, ids, ub=None):
    """Search all mixtures of frozen policies on the selected periods."""
    names = list(bank)
    if names[0] != "SA":
        raise ValueError("first path must be the always-admit reference")
    groups = [[bank[m][0][i] for m in names] for i in ids]
    if len(names) ** len(ids) > 6**6:
        raise ValueError("unsupported cell")
    choices = np.array(list(product(range(len(names)), repeat=len(ids))))
    latency = np.array([[[p["e2e"] for p in g] for g in row] for row in groups])
    busy = np.array(
        [
            [max(p["finish"] for p in g) - min(p["arrival"] for p in g) for g in row]
            for row in groups
        ]
    )
    ix = (np.arange(len(ids)), choices)
    pooled = latency[ix].reshape(len(choices), -1)
    tail = np.percentile(pooled, 99, axis=1)
    b = audit.score([row[0] for row in groups])
    scale = np.mean([p["x"] + p["y"] for row in groups for p in row[0]]) / 250
    tps = sum(p["y"] for row in groups for p in row[0]) / busy[ix].sum(axis=1)
    reward = -(3 * pooled.mean(axis=1) + 0.5 * tail) / scale + 0.5 * tps / 1000

    def feasible(ref):
        return (tail <= 1.01 * ref["p99"]) & (tps >= 0.99 * ref["out_tps"])

    fixed = (choices == choices[:, :1]).all(axis=1)

    def pick(mask, ref=b):
        k = int(np.argmax(np.where(mask, reward, -np.inf)))
        if not mask[k] or reward[k] <= ref["reward"] + 1e-10:
            return ["SA" if ref is b else "UB"] * len(ids)
        path = [names[m] for m in choices[k]]
        s = audit.score([bank[m][0][i] for m, i in zip(path, ids, strict=True)])
        if not bound.allowed(s, ref) or abs(s["reward"] - reward[k]) > 1e-10:
            raise ValueError("invalid pooled oracle")
        return path

    selected = pick(fixed & feasible(b)), pick(feasible(b))
    if ub is None:
        return selected
    # UniBoost retains its own history and is eligible only as a whole-cell fallback.
    u = audit.score([ub[i] for i in ids])
    return *selected, pick(fixed & feasible(u), u), pick(feasible(u), u)


def replay(bank, levels, routes, ub):
    # The only varying action is the prefill deferral. The loaded policies
    # use frozen history and local states, and requests drain between periods.
    out = {}
    all_ids = list(range(run.exp.WARM, run.exp.WINDOWS))
    cell = [[j for j in all_ids if levels[j] == lev] for lev in ("high", "low")]

    def static(m):
        delta = 0.0
        for ids in cell:
            s, b = [audit.score([bank[k][0][i] for i in ids]) for k in (m, "SA")]
            if not bound.allowed(s, b):
                return -np.inf
            delta += s["reward"] - b["reward"]
        return delta

    for name in (
        "customer_ceiling",
        "cell_ceiling",
        "period_ceiling",
        "cell_vs_ub",
        "period_vs_ub",
    ):
        out[name] = {}
    winner = max(bank, key=static)
    for ids in cell:
        if len(ids) != 6:
            raise ValueError("expected six matched periods per cell")
        fixed, flex, ub_fixed, ub_flex = ceiling(bank, ids, ub)
        out["cell_vs_ub"].update(zip(ids, ub_fixed, strict=True))
        out["period_vs_ub"].update(zip(ids, ub_flex, strict=True))
        out["customer_ceiling"].update(dict.fromkeys(ids, winner))
        out["cell_ceiling"].update(zip(ids, fixed, strict=True))
        out["period_ceiling"].update(zip(ids, flex, strict=True))
    for item in routes:
        out["map_" + item["kind"]] = dict.fromkeys(all_ids, item["policy"])
    bank = {**bank, "UB": (ub, dict.fromkeys(all_ids, run.old.t.WAIT))}
    for name, selected in out.items():
        yield (
            name,
            {i: bank[m][0][i] for i, m in selected.items()},
            {i: bank[m][1][i] for i, m in selected.items()},
            selected,
        )
