"""Separate ablation: fit a small rule library with hard constraints on all fit groups."""

import itertools
import json
from statistics import mean

import train_servegen_v20 as train

root, exp = train.root, train.exp


def library():
    # Conservative first-match rules. An extra request left waiting can
    # make a later swap useful even if the very next slot is released soon.
    yield {"kind": "guard", "min_probability": 1.1}
    for conf, extra, risk in itertools.product((0.5, 0.6, 0.7), (1, 2, 3), (0, 1, 2)):
        yield {
            "kind": "constrained",
            "min_probability": conf,
            "surplus": extra,
            "risk": risk,
        }


def score(r, rule):
    plan = train.chosen(r, rule)
    k = r["lookup"][plan]
    return dict(
        swaps=sum(i > 0 for i in plan),
        **{key: float(v[k]) for key, v in r["scores"].items()},
    )


def fit(rows):
    policies = list(library())
    results = [[score(r, rule) for r in rows] for rule in policies]

    def best(mask):
        feasible = [
            i
            for i, row in enumerate(results)
            if not any(row[k]["breaches"] for k in mask)
        ]
        return max(
            feasible,
            key=lambda i: (
                sum(results[i][k]["gain"] for k in mask),
                -sum(results[i][k]["swaps"] for k in mask),
            ),
        )

    choice = best(range(len(rows)))
    records = []
    for c in sorted({r["client"] for r in rows}):
        i = best([k for k, r in enumerate(rows) if r["client"] != c])
        for k, r in enumerate(rows):
            if r["client"] == c:
                records.append(
                    dict(
                        client=c,
                        level=r["level"],
                        warm=int(r["items"][0]["window"] < 12),
                        rule=i,
                        **results[i][k],
                    )
                )
    return choice, policies[choice], records


def train_only():
    data = json.loads((train.TRAIN / "map.json").read_text())
    for r in data:
        train.prepare(r)
    i, rule, rows = fit(data)
    exp.cal.pin(root / "constrained.json", dict(rule, training=train.fingerprint()))
    exp.cal.write(root / "constrained_cv.csv", rows)
    print(
        i,
        rule,
        {
            k: (sum if k in ("breaches", "swaps") else mean)(r[k] for r in rows)
            for k in (
                "swaps",
                "breaches",
                "utility",
                "gain",
                "e2e_pct",
                "p99_pct",
                "out_tps_pct",
            )
        },
    )


if __name__ == "__main__":
    train_only()
