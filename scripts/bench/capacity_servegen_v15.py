"""A restricted action menu selected by risk-adjusted paired teacher returns."""

import json
from itertools import product
from statistics import mean

import servegen_v15 as run

from src.serving.schedule.policy import release_actor as actor


def evaluate(tree, cfg):
    for obs, x, labels in tree:
        n = actor.capacity(obs, x, cfg)
        if n:
            r = labels[n - 1]["effect"]
            return run.old.utility(r), r["gain"], int(not r["safe"]), 1
    return 0.0, 0.0, 0, 0


def best(table, clients, omit=None, candidates=None):
    return max(
        range(len(table)) if candidates is None else candidates,
        key=lambda i: mean(
            s[0] for c, s in zip(clients, table[i], strict=True) if c != omit
        ),
    )


def fit(a):
    profiles = json.loads((a.root / "profiles.json").read_text())
    data = json.loads((a.root / "teacher.json").read_text())
    clients = [r["client"] for r in data]
    paths = [
        [
            (
                e["obs"],
                actor.features(e["obs"], profiles[str(r["client"])]),
                e["labels"],
            )
            for e in r["events"]
        ]
        for r in data
    ]
    menu = [
        {"spill": s, "min_width": w, "trigger": t, "max_overflow": p, "admit": k}
        for s, w, t, p, k in product(
            ["empty", "fit", "any"], [3, 2, 4], [0.5, 0.0], [0.25, 0.5, 1.0], [2, 1, 3]
        )
    ]
    table = [[evaluate(tree, cfg) for tree in paths] for cfg in menu]
    index = best(table, clients)
    records = []
    for i, scores in enumerate(table):
        records.append(
            dict(
                **menu[i],
                utility=mean(s[0] for s in scores),
                gain=mean(s[1] for s in scores),
                breaches=sum(s[2] for s in scores),
                acted=sum(s[3] for s in scores),
            )
        )

    def holdout(candidates=None):
        folds = {c: best(table, clients, c, candidates) for c in sorted(set(clients))}
        return [
            dict(
                client=c,
                level=data[j]["level"],
                **menu[folds[c]],
                utility=table[folds[c]][j][0],
                gain=table[folds[c]][j][1],
                breach=table[folds[c]][j][2],
                acted=table[folds[c]][j][3],
            )
            for j, c in enumerate(clients)
        ]

    held = holdout()
    print(
        "train",
        records[index],
        "held",
        mean(r["utility"] for r in held),
        mean(r["gain"] for r in held),
        sum(r["acted"] for r in held),
    )
    run.exp.cal.write(a.root / "capacity_menu.csv", records)
    run.exp.cal.write(a.root / "capacity_cv.csv", held)
    # Limit to plans which fit next P batch and satisfy forecast D headroom.
    candidates = [
        i
        for i, m in enumerate(menu)
        if m["spill"] == "fit" and m["max_overflow"] == 0.25
    ]
    chosen = best(table, clients, candidates=candidates)
    held = holdout(candidates)
    run.exp.cal.write(a.root / "bounded_cv.csv", held)
    run.exp.cal.pin(
        a.root / "bounded.json", {"kind": "release_v15", "capacity": menu[chosen]}
    )
    print("bounded", records[chosen])
    run.exp.cal.pin(
        a.root / "capacity.json", {"kind": "release_v15", "capacity": menu[index]}
    )


if __name__ == "__main__":
    fit(run.options())
