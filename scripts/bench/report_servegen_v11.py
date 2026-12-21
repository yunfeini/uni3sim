"""Finite-menu ceilings, matched replication and train-only distribution selectors."""

import json
from collections import defaultdict
from statistics import mean

import history_servegen_v11 as history
import numpy as np
import servegen_v11 as study

MENU = history.MENU
TOL = 1e-8
TPS = "output_token_throughput_per_s"
METRICS = ("e2e_mean_s", "e2e_p99_s", TPS, "ttft_mean_s", "tpot_mean_s")
FEATURES = {
    "tail": history.FEATURES[:1],
    "means": history.FEATURES[:3],
    "shape": history.FEATURES[:-1],
    "shape_iat": history.FEATURES,
}
# Keep one public rule for numerical ties across training and replay.
PRIORITY = ("uniboost", "warm", "SS", "AS", "SA", "AA")


def winner(scores):
    best = max(scores.values())
    return next(m for m in PRIORITY if m in scores and scores[m] >= best - TOL)


def panel(rows):
    groups = defaultdict(dict)
    for r in rows:
        k = r["profile"], r["load"], r["draw"]
        if r["policy"] in groups[k]:
            raise ValueError("duplicate run")
        groups[k][r["policy"]] = r
    clients = {k[0] for k in groups}
    if (
        not clients
        or set(groups)
        != {(c, l, d) for c in clients for l in study.cal.LOADS for d in (0, 1)}
        or any(set(g) != set(MENU) for g in groups.values())
    ):
        raise ValueError("missing paired run")
    return dict(sorted(groups.items()))


def scores(groups, keys):
    return {m: mean(groups[k][m]["reward"] for k in keys) for m in MENU}


def shared(groups, group_by, menu=MENU):
    bins = defaultdict(list)
    for k in groups:
        bins[group_by(k)].append(k)
    result = {}
    for keys in bins.values():
        y = scores(groups, keys)
        choice = winner({m: y[m] for m in menu})
        result.update(dict.fromkeys(keys, choice))
    return result


def selectors(train, targets, profiles):
    """One action per client/load, without accessing any target outcomes."""
    clients = sorted({c for c, _, _ in train})
    if set(clients) & {c for c, _, _ in targets}:
        raise ValueError("overlapping clients")
    result = {
        "train_fixed": dict.fromkeys(targets, winner(scores(train, list(train)))),
        "train_load": {},
    }
    for c, l, draw in targets:
        key = (c, l, draw)
        result["train_load"][key] = winner(
            scores(train, [k for k in train if k[1] == l])
        )
        for kind, fields in FEATURES.items():

            def features(ds, fields=fields):
                return [np.log1p(profiles[ds][f]) for f in fields]

            x = np.array([features(ds) for ds in clients])
            distance = np.linalg.norm(
                (x - features(c)) / x.std(0).clip(0.000001), axis=1
            )
            order = np.argsort(distance, kind="stable")
            for n in (1, 3, 5):
                near = [(clients[i], l, d) for i in order[:n] for d in (0, 1)]
                result.setdefault(f"{kind}_{n}", {})[key] = winner(scores(train, near))
    return result


def safe(row, anchor, limit=0.01):
    return row["e2e_p99_s"] <= anchor["e2e_p99_s"] * (1 + limit) and row[TPS] >= anchor[
        TPS
    ] * (1 - limit)


def hindsight(groups, profiles):
    # Fit each grouping on one draw, then score it on its independent
    # replicate. These are stability diagnostics, never teacher training.
    bins = {
        "fixed": lambda k: 0,
        "load": lambda k: k[1],
        "gamma": lambda k: (profiles[k[0]]["gamma"], k[1]),
        "profile": lambda k: k[:2],
    }
    varying = {
        "vary_p": ("AS", "SS"),
        "vary_d": ("SA", "SS"),
        "vary_both": ("AA", "AS", "SA", "SS"),
    }
    plans = {
        **{"best_" + name: shared(groups, key) for name, key in bins.items()},
        "best_draw": shared(groups, lambda k: k),
        "phase_fixed": shared(groups, lambda k: 0, varying["vary_both"]),
        "safe_draw": {},
        "safe_profile": {},
    }
    for name, menu in varying.items():
        plans[name] = shared(groups, bins["profile"], menu)
        current = shared(groups, lambda k: k, menu)
        plans["other_" + name] = {(c, l, 1 - d): m for (c, l, d), m in current.items()}
    for name, group in bins.items():
        current = shared(groups, lambda k, group=group: (group(k), k[2]))
        plans["other_" + name] = {(c, l, 1 - d): m for (c, l, d), m in current.items()}
    for key in groups:
        c, l, _ = key
        for name, keys in (
            ("safe_draw", [key]),
            ("safe_profile", [(c, l, 0), (c, l, 1)]),
        ):
            valid = [
                m
                for m in MENU
                if all(safe(groups[k][m], groups[k]["uniboost"]) for k in keys)
            ]
            plans[name][key] = min(
                valid, key=lambda m: mean(groups[k][m]["e2e_mean_s"] for k in keys)
            )
    return plans


def interaction(y):
    """Value of seeing D if A/S downstream rules have equal probability."""
    u, v = y["SA"] - y["AA"], y["SS"] - y["AS"]
    bonus = (max(0, u) + max(0, v) - max(0, u + v)) / 2
    return {
        "delta_p_given_A": u,
        "delta_p_given_S": v,
        "interaction": v - u,
        "reversal": int(u * v < 0 and min(abs(u), abs(v)) >= 1e-4),
        "value_d_known": bonus,
    }


def winners(y):
    return [m for m in MENU if y[m] >= max(y.values()) - TOL]


def stability(groups, c, load):
    """Compare sets of maximizers to avoid counting switches between ties."""
    left, right = [scores(groups, [(c, load, d)]) for d in (0, 1)]
    a, b = interaction(left), interaction(right)
    return {
        "ties0": "/".join(winners(left)),
        "ties1": "/".join(winners(right)),
        "common_winner": int(bool(set(winners(left)) & set(winners(right)))),
        "repeated_reversal": int(
            a["reversal"]
            and b["reversal"]
            and a["delta_p_given_A"] * b["delta_p_given_A"] > 0
        ),
    }


def summarize(choices, groups, ref="uniboost"):
    pairs = [(groups[k][m], groups[k][ref]) for k, m in choices.items()]
    delta = [a["reward"] - b["reward"] for a, b in pairs]
    return {
        "n": len(pairs),
        "reward": mean(a["reward"] for a, _ in pairs),
        "delta_reward": mean(delta),
        "wins": sum(v > TOL for v in delta),
        "ties": sum(abs(v) <= TOL for v in delta),
        "losses": sum(v < -TOL for v in delta),
        "violations": sum(not safe(a, b) for a, b in pairs),
        **{
            s + "_pct": mean(100 * (a[s] / b[s] - 1) for a, b in pairs) for s in METRICS
        },
    }


def evaluate(rows, profiles):
    train, valid = (panel([r for r in rows if r["split"] == s]) for s in study.SPLITS)
    plans = selectors(train, list(valid), profiles)
    plans.update(hindsight(valid, profiles))
    plans.update({m: dict.fromkeys(valid, m) for m in MENU})
    results = []
    for label, choices in plans.items():
        for load in ("all", *study.cal.LOADS):
            selected = {
                k: m for k, m in choices.items() if load == "all" or k[1] == load
            }
            results.append({"rule": label, "load": load, **summarize(selected, valid)})
    matrix = []
    draws = []
    for split, groups in zip(study.SPLITS, (train, valid), strict=True):
        for c, l, d in groups:
            key = c, l, d
            y = scores(groups, [key])
            draw = {
                "split": split,
                "profile": c,
                "load": l,
                "draw": d,
                "winner": winner(y),
                **y,
                **interaction(y),
            }
            draws.append(draw)
            if d:
                continue
            y = scores(groups, [(c, l, i) for i in (0, 1)])
            matrix.append(
                {
                    "split": split,
                    "profile": c,
                    "load": l,
                    **profiles[c],
                    **y,
                    "winner": winner(y),
                    "win0": winner(scores(groups, [(c, l, 0)])),
                    "win1": winner(scores(groups, [(c, l, 1)])),
                    **stability(groups, c, l),
                    **interaction(y),
                }
            )
    actions = [
        {
            "profile": k[0],
            "load": k[1],
            "draw": k[2],
            **{m: p[k] for m, p in plans.items() if m not in MENU},
        }
        for k in valid
    ]
    influence = []
    for c in sorted({k[0] for k in valid}):
        remaining = {k: g for k, g in valid.items() if k[0] != c}
        reduced = {
            **selectors(train, list(remaining), profiles),
            **hindsight(remaining, profiles),
        }
        for label, choices in reduced.items():
            influence.append(
                {"omitted": c, "rule": label, **summarize(choices, remaining)}
            )
    return {
        "effects": results,
        "map": matrix,
        "draws": draws,
        "choices": actions,
        "omit_client": influence,
    }


def report(a):
    import audit_servegen_v11 as audit

    rows = audit.audit(a)
    profiles = json.loads((a.root / "profiles.json").read_text())
    tables = evaluate(rows, profiles)
    for name, values in {"episodes": rows, **tables}.items():
        study.cal.write(a.root / f"{name}.csv", values)
    for r in tables["effects"]:
        if r["load"] == "all":
            print(
                r["rule"],
                *[
                    round(r[k], 6)
                    for k in (
                        "reward",
                        "delta_reward",
                        "violations",
                        *(s + "_pct" for s in METRICS),
                    )
                ],
            )


if __name__ == "__main__":
    report(study.options())
