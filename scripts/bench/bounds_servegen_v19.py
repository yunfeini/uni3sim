"""Separate the value of a per-event choice from switching the entire stream to UB."""

import csv
from collections import defaultdict
from statistics import mean

import numpy as np
import train_servegen_v19 as train

root = train.root


def trajectories(split):
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with (root / split / "paths.csv").open() as stream:
        for r in csv.DictReader(stream):
            rows[r["client"], r["level"]][int(r["window"])][r["arm"]].append(r)
    return rows


def attribution(split):
    with (root / split / "dispatch.csv").open() as f:
        active = {
            (r["client"], int(r["window"]))
            for r in csv.DictReader(f)
            if int(r["offered"])
        }
    for (client, level), periods in trajectories(split).items():
        for j, block in sorted(periods.items()):
            if (client, j) not in active:
                continue

            def outcomes(arm, block=block):
                paths = block[arm]
                e2e = [float(p["e2e"]) for p in paths]
                scale = mean(int(p["x"]) + int(p["y"]) for p in paths) / 250
                busy = max(float(p["finish"]) for p in paths) - min(
                    float(p["arrival"]) for p in paths
                )
                tps = sum(int(p["y"]) for p in paths) / busy
                tail = np.percentile(e2e, 99)
                return np.array(
                    [
                        -(3 * mean(e2e) + 0.5 * tail) / scale + 0.5 * tps / 1000,
                        1000 * mean(e2e),
                        1000 * tail,
                        tps,
                        *(
                            1000 * mean(float(p[k]) for p in paths)
                            for k in train.table.audit.STAGES
                        ),
                    ]
                )

            for d in ("A", "S", "R"):
                delta = outcomes("P" + d) - outcomes(d)
                if abs(delta[1] - sum(delta[4:])) > 1e-7:
                    raise ValueError("inconsistent stage attribution")
                yield dict(
                    split=split,
                    client=client,
                    level=level,
                    window=j,
                    order=d,
                    **dict(
                        zip(
                            (
                                "gain",
                                "delta_mean",
                                "delta_p99",
                                "delta_tps",
                                *(k + "_ms" for k in train.table.audit.STAGES),
                            ),
                            delta,
                            strict=True,
                        )
                    ),
                )


def groups(split):
    for (client, level), data in trajectories(split).items():
        if len(data) != 6:
            raise ValueError("incomplete load")
        items = []
        total = tokens = 0
        for _, block in sorted(data.items()):
            variants = {}
            for m in (*train.ARMS, "UB"):
                group = block[m]
                if len(group) != 12:
                    raise ValueError("incomplete burst")
                variants[m] = {
                    "latency": [float(r["e2e"]) for r in group],
                    "busy": max(float(r["finish"]) for r in group)
                    - min(float(r["arrival"]) for r in group),
                }
            total += sum(int(r["x"]) + int(r["y"]) for r in block["UB"])
            tokens += sum(int(r["y"]) for r in block["UB"])
            items.append({"arms": variants, "n": 1})
        baseline = [v["arms"]["UB"] for v in items]
        y = np.concatenate([v["latency"] for v in baseline])
        scale = total / 72 / 250
        tps = tokens / sum(v["busy"] for v in baseline)
        tail = float(np.percentile(y, 99))
        ub = {
            "e2e": float(y.mean()),
            "p99": tail,
            "out_tps": tps,
            "reward": -(3 * y.mean() + 0.5 * tail) / scale + 0.5 * tps / 1000,
        }
        yield (
            (client, level),
            {"items": items, "ub": ub, "scale": scale, "tokens": tokens},
        )


def assess(record, menu):
    out = train.enumerate_scores(record, menu)
    mask = out["breaches"] == 0
    feasible = out["gain"][mask]
    # A single fixed response to every proposal in the same load stratum.
    stride = sum(len(menu) ** k for k in range(len(record["items"])))
    fixed = out["gain"][::stride][mask[::stride]]
    return {
        "feasible": int(len(feasible) > 0),
        "fixed_feasible": int(len(fixed) > 0),
        "best_fixed": float(fixed.max(initial=0.0)),
        "best_event": float(feasible.max(initial=0.0)),
        "without_fallback": float(feasible.max()) if len(feasible) else None,
    }


def downstream(record, choices):
    """Freeze actual P decisions and enumerate only the downstream order."""
    menu = ("A", "S", "R")
    items = []
    index = 0
    for item, arm in zip(record["items"], choices, strict=True):
        if arm not in train.ARMS:
            raise ValueError("unknown online decision")
        index = index * len(menu) + menu.index(arm[-1])
        arms = {d: item["arms"][arm[:-1] + d] for d in menu}
        items.append({"arms": arms, "n": 1})
    scores = train.enumerate_scores(dict(record, items=items), menu)
    valid = np.flatnonzero(scores["breaches"] == 0)
    candidates = valid if len(valid) else np.arange(len(scores["gain"]))
    best = candidates[scores["gain"][candidates].argmax()]
    orders = np.unravel_index(best, (len(menu),) * len(items))
    return {
        "feasible": int(bool(len(valid))),
        "baseline": " ".join(choices),
        "choice": " ".join(
            a[:-1] + menu[i] for a, i in zip(choices, orders, strict=True)
        ),
        "actual": float(scores["gain"][index]),
        "gain": float(scores["gain"][best]),
        "delta_d": float(scores["gain"][best] - scores["gain"][index]),
        "p99_pct": float(scores["p99_pct"][best]),
        "out_tps_pct": float(scores["out_tps_pct"][best]),
    }


def conditional(split):
    with (root / split / "cells.csv").open() as f:
        data = {
            (r["client"], r["level"]): r
            for r in csv.DictReader(f)
            if r["method"] == "V19"
        }
    for key, rec in groups(split):
        online = data[key]
        result = downstream(rec, online["choice"].split())
        if abs(result["actual"] - float(online["gain"])) > 1e-8:
            raise ValueError("D analysis differs from native run")
        yield dict(split=split, client=key[0], level=key[1], **result)


def run():
    output = []
    for split in ("teacher", "holdout", "fresh"):
        for menu, actions in (("P", ("A", "PA")), ("joint", train.ARMS)):
            rows = [
                dict(split=split, client=c, level=l, menu=menu, **assess(rec, actions))
                for (c, l), rec in groups(split)
            ]
            output.extend(rows)
            print(
                split,
                menu,
                len(rows),
                sum(r["feasible"] for r in rows),
                mean(r["best_fixed"] for r in rows),
                mean(r["best_event"] for r in rows),
            )
    train.exp.cal.write(root / "bounds.csv", output)
    train.exp.cal.write(
        root / "attribution.csv",
        [r for split in ("teacher", "holdout", "fresh") for r in attribution(split)],
    )
    train.exp.cal.write(
        root / "downstream.csv",
        [r for split in ("holdout", "fresh") for r in conditional(split)],
    )


if __name__ == "__main__":
    run()
