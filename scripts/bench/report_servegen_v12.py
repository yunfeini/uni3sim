"""Fit the Gauss8 teacher map before opening validation outcomes."""

from statistics import mean

import audit_servegen_v12 as audit
import gauss8_servegen_v12 as g8

exp = audit.exp
MENU = exp.METHODS
LEVELS = tuple(exp.cal.LOADS)
TOL = 1e-8


def panel(rows, split):
    result = {}
    for r in rows:
        if r["split"] != split:
            continue
        key = (r["client"], r["load"])
        if r["method"] in result.setdefault(key, {}):
            raise ValueError("duplicate action")
        result[key][r["method"]] = r
    clients = {c for c, _ in result}
    expected = set(MENU) | ({"U0"} if split == "validation" else set())
    if (
        not clients
        or set(result) != {(c, l) for c in clients for l in LEVELS}
        or any(set(g) != expected for g in result.values())
    ):
        raise ValueError("incomplete or unpaired map")
    return result


def rewards(panel, clients, levels=LEVELS):
    return {
        m: mean(panel[c, l][m]["reward"] for c in clients for l in levels) for m in MENU
    }


def winner(values):
    return next(m for m in MENU if values[m] >= max(values.values()) - TOL)


def build_map(rows, profiles):
    train = panel(rows, "teacher")
    clients = sorted({c for c, _ in train})
    if any(r["split"] != "teacher" for r in rows):
        raise ValueError("non-teacher rows")
    return {
        "profiles": {c: profiles[c] for c in clients},
        "actions": MENU,
        "labels": rows,
        "fixed": winner(rewards(train, clients)),
        "load": {l: winner(rewards(train, clients, [l])) for l in LEVELS},
    }


def choose(model, queries):
    teacher = {int(c): key for c, key in model["profiles"].items()}
    queries = {int(c): key for c, key in queries.items()}
    if set(queries) & set(teacher):
        raise ValueError("overlapping teacher and query")
    train = panel(model["labels"], "teacher")
    predictions = []
    for c, profile in queries.items():
        for kind in ("gamma", "g8_y", "g8_xy"):
            for k in (1, 3, 5):
                near = g8.neighbors(teacher, profile, kind, k)
                for l in (*LEVELS, "both"):
                    y = rewards(train, near, LEVELS if l == "both" else [l])
                    predictions.append(
                        dict(
                            client=c,
                            rule=f"{kind}_{k}",
                            load=l,
                            neighbors="/".join(map(str, near)),
                            choice=winner(y),
                            **y,
                        )
                    )
    return predictions


def plans(model, valid, pred):
    clients = sorted({c for c, _ in valid})
    fixed = winner(rewards(valid, clients))
    rules = {m: dict.fromkeys(valid, m) for m in (*MENU, "U0")}
    rules["train_fixed"] = dict.fromkeys(valid, model["fixed"])
    rules["train_load"] = {key: model["load"][key[1]] for key in valid}
    for row in pred:
        c, l = row["client"], row["load"]
        if l == "both":
            for level in LEVELS:
                rules.setdefault(row["rule"], {})[c, level] = row["choice"]
        else:
            rules.setdefault(row["rule"] + "_load", {})[c, l] = row["choice"]
    rules["best_fixed"] = dict.fromkeys(valid, fixed)
    rules["best_load"] = {
        (c, l): winner(rewards(valid, clients, [l])) for c, l in valid
    }
    rules["best_client"] = {(c, l): winner(rewards(valid, [c])) for c, l in valid}
    rules["best_cell"] = {(c, l): winner(rewards(valid, [c], [l])) for c, l in valid}
    rules["safe"] = {}
    for key, g in valid.items():
        allow = [m for m in MENU if safe(g[m], g["UB"])]
        rules["safe"][key] = min(allow, key=lambda m: g[m]["e2e"])
    return rules


def safe(r, base):
    return r["p99"] <= base["p99"] * 1.01 and r["out_tps"] >= base["out_tps"] * 0.99


def summarize(valid, actions, base="UB"):
    if set(valid) != set(actions):
        raise ValueError("unpaired actions")
    pairs = [(g[actions[key]], g[base]) for key, g in valid.items()]
    gains = [r["reward"] - b["reward"] for r, b in pairs]
    return dict(
        n=len(pairs),
        delta=mean(gains),
        wins=sum(v > TOL for v in gains),
        ties=sum(abs(v) <= TOL for v in gains),
        losses=sum(v < -TOL for v in gains),
        violations=sum(not safe(r, b) for r, b in pairs),
        **{
            m + "_pct": mean(100 * (r[m] / b[m] - 1) for r, b in pairs)
            for m in audit.METRICS
        },
        **{m: mean(r[m] for r, b in pairs) for m in (*audit.METRICS, "wall_tps")},
    )


def report(a):
    data = exp.prepare(a)
    keys = g8.profiles(a, data)
    teacher, holdout = (
        {c: w for c, w in data.items() if w["split"] == split}
        for split in ("teacher", "validation")
    )
    train_rows = audit.audit(a, teacher, MENU, save=False)
    model = build_map(train_rows, keys)
    exp.cal.pin(a.root / "teacher_map.json", model)
    pred = choose(model, {c: keys[c] for c in holdout})
    exp.cal.pin(a.root / "predictions.json", pred)
    exp.cal.write(a.root / "predictions.csv", pred)
    cells = audit.audit(a, data, MENU)
    valid = panel(cells, "validation")
    policy = plans(model, valid, pred)
    actions = [
        dict(client=c, load=l, **{m: p[c, l] for m, p in policy.items()})
        for c, l in valid
    ]
    exp.cal.write(a.root / "choices.csv", actions)
    summary = []
    for label, plan in policy.items():
        for level in ("all", *LEVELS):
            subset = {k: v for k, v in valid.items() if level == "all" or k[1] == level}
            active = {k: plan[k] for k in subset}
            for baseline in ("UB", "U0"):
                result = summarize(subset, active, baseline)
                summary.append(
                    dict(rule=label, load=level, baseline=baseline, **result)
                )
                if level == "all" and baseline == "UB":
                    print(
                        label,
                        *[
                            round(result[f], 6)
                            for f in (
                                "delta",
                                "violations",
                                *[m + "_pct" for m in audit.METRICS],
                            )
                        ],
                    )
    exp.cal.write(a.root / "effects.csv", summary)
    influence = []
    for c in holdout:
        sub = {k: g for k, g in valid.items() if k[0] != c}
        for name, plan in plans(
            model, sub, [p for p in pred if p["client"] != c]
        ).items():
            influence.append(dict(omitted=c, rule=name, **summarize(sub, plan)))
    exp.cal.write(a.root / "omit_client.csv", influence)


if __name__ == "__main__":
    report(exp.options())
