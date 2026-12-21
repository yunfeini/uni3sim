"""Ablate stopping policies. Compare pooled scores to the actual rollout."""

import csv
import json
from statistics import mean

import train_servegen_v20 as train

table, root, exp, MENU = train.table, train.root, train.exp, train.MENU
audit = table.audit


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plans(r, policy, learned):
    n = [b["n"] for b in r["items"]]
    fixed = [tuple(i if k >= i else 0 for k in n) for i in range(len(MENU))]
    score = r["scores"]
    feasible = [seq for seq in fixed if not score["breaches"][r["lookup"][seq]]]
    candidate = max(feasible, key=lambda seq: score["gain"][r["lookup"][seq]])
    return {
        "UB": fixed[0],
        "first": fixed[1],
        "second": fixed[2],
        "third": fixed[3],
        "guard": train.chosen(r, {"kind": "guard", "min_probability": 0.60}),
        "learned": train.chosen(r, learned),
        "V20": train.chosen(r, policy),
        "fixed": candidate,
        "bound": tuple(train.best(r)),
    }


def row(r, meta, method, actions, bank, baseline):
    ids = [b["window"] for b in r["items"]]
    groups = [bank[MENU[i]][j] for j, i in zip(ids, actions, strict=True)]
    if method == "V20" and "live" in bank:
        groups = [bank["live"][j] for j in ids]
    result = audit.score(groups)
    delta = table.difference(result, baseline)
    idx = r["lookup"][actions]
    if any(
        abs(delta[k] - r["scores"][k][idx]) > 1e-7
        for k in ("gain", "e2e_pct", "p99_pct", "out_tps_pct")
    ) or delta["safe"] != bool(not r["scores"]["breaches"][idx]):
        raise ValueError(("pooled statistic mismatch", meta, method))
    return dict(
        **meta,
        method=method,
        choice=" ".join(map(str, actions)),
        offered=sum(b["n"] > 0 for b in r["items"]),
        total=sum(b["n"] for b in r["items"]),
        events=sum(i or b["n"] for i, b in zip(actions, r["items"], strict=True)),
        swaps=sum(i > 0 for i in actions),
        changed=sum(
            b["arms"][MENU[i]]["changed"]
            for i, b in zip(actions, r["items"], strict=True)
        ),
        **result,
        **delta,
    )


def summary(rows):
    for method in dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == method]
        yield dict(
            method=method,
            cells=len(sel),
            breaches=sum(not r["safe"] for r in sel),
            **{
                k: sum(r[k] for r in sel)
                for k in ("offered", "total", "events", "swaps", "changed")
            },
            **{
                k: mean(r[k] for r in sel)
                for k in ("gain", *audit.METRICS, *(m + "_pct" for m in audit.METRICS))
            },
        )


def report(a):
    cases = table.run.data(a)
    records = json.loads((a.root / "map.json").read_text())
    policy = train.load()
    learned = json.loads((root / "learned.json").read_text())
    if learned["training"] != policy["training"]:
        raise ValueError("wrong learned actor")
    cells = []
    events = []
    for c, w in cases.items():
        methods = MENU + (("live",) if a.split == "holdout" else ())
        bank, logs = table.bank(a, c, w, methods)
        for level, ids in table.run.prev.blocks(w):
            meta = {"client": c, "level": level}
            (r,) = [
                r
                for r in records
                if r["client"] == c
                and r["level"] == level
                and r["items"][0]["window"] >= exp.WARM
            ]
            if [b["window"] for b in r["items"]] != ids or any(
                logs[b["window"]] != b["events"] for b in r["items"]
            ):
                raise ValueError("map drift")
            train.prepare(r)
            plan = plans(r, policy, learned)
            base = audit.score([bank["keep"][j] for j in ids])
            for m, actions in plan.items():
                cells.append(row(r, meta, m, actions, bank, base))
            for j, b in enumerate(r["items"]):
                selected = plan["V20"][j]
                for i, e in enumerate(b["events"], 1):
                    obs = e["obs"]
                    arm = b["arms"][MENU[i]]
                    events.append(
                        dict(
                            **meta,
                            window=b["window"],
                            ordinal=i,
                            free=obs["free"],
                            waiting=obs["waiting"],
                            old=obs["old"][1],
                            new=obs["new"][1],
                            confidence=obs["confidence"],
                            reached=int(not selected or selected >= i),
                            taken=int(selected == i),
                            oracle=int(plan["bound"][j] == i),
                            changed=arm["changed"],
                            marginal=arm["marginal"]["gain"],
                            **arm["burst"],
                        )
                    )
    exp.cal.write(a.root / "cells.csv", cells)
    exp.cal.write(a.root / "summary.csv", list(summary(cells)))
    if events:
        exp.cal.write(a.root / "events.csv", events)


if __name__ == "__main__":
    report(table.run.options())
