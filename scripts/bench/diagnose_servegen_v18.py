"""Measure how well a teacher's early winners predict later winners."""

import csv
import json
from argparse import Namespace
from statistics import mean

import train_servegen_v18 as train

table, exp, root = train.table, train.exp, train.ROOT


def metric_rows(bank, ids):
    scores = {m: table.audit.score([bank[m][0][j] for j in ids]) for m in bank}
    return {
        m: dict(
            **table.old.bound.effect(s, scores["UB"]),
            safe=table.old.bound.allowed(s, scores["UB"]),
        )
        for m, s in scores.items()
    }


def test_prefix(split):
    a = Namespace(split=split, root=root / split, source=exp.cal.ROOT)
    output = []
    for c, w in table.study.data(a).items():
        bank = {m: table.read(a, c, w, m) for m in table.MENU}
        table.verify(c, bank)
        early, late = [], []
        for level in table.last.LOADS:
            ids = [j for j in range(exp.WARM, exp.WINDOWS) if w["levels"][j] == level]
            early.append(metric_rows(bank, ids[int(split == "teacher") : 3]))
            late.append(metric_rows(bank, ids[3:]))
        for level, before, after in zip(table.last.LOADS, early, late, strict=True):
            for method, choice in (
                ("early_profile", table.choose(early, table.MENU)),
                ("early_load", table.choose([before], table.MENU)),
                ("late_oracle", table.choose([after], table.MENU)),
            ):
                output.append(
                    dict(
                        split=split,
                        client=c,
                        level=level,
                        method=method,
                        choice=choice,
                        early_gain=before[choice]["gain"],
                        **after[choice],
                    )
                )
    return output


def known_load(data, model):
    result = []
    for i, level in enumerate(table.last.LOADS):
        for c, (x, rows) in data.items():
            if tuple(rows) != table.MENU:
                continue
            fold = {
                k: (v, {m: [r[i]] for m, r in cases.items()})
                for k, (v, cases) in data.items()
                if k != c
            }
            pred = train.predict(train.fit(fold, model["steps"]), x)
            choice = train.select(pred, model["limit"])
            result.append(dict(rows[choice][i], method="known_load"))
    return result


def known_holdout(data, model):
    profiles = json.loads((root / "holdout/profiles.json").read_text())
    decisions = {}
    for i, level in enumerate(table.last.LOADS):
        projected = {
            c: (x, {m: [r[i]] for m, r in cases.items()})
            for c, (x, cases) in data.items()
        }
        router = train.fit(projected, model["steps"])
        for c, p in profiles.items():
            decisions[c, level] = train.select(
                train.predict(router, train.features(p)), model["limit"]
            )
    with (root / "holdout/cells.csv").open() as stream:
        out = [
            dict(r, method="known_load")
            for r in csv.DictReader(stream)
            if decisions[r["client"], r["level"]] == r["method"]
        ]
    if len(out) != len(decisions):
        raise ValueError("missing evaluation trajectories")
    exp.cal.write(root / "holdout/known_load.csv", out)


def run():

    model = train.load()
    data = train.samples(
        json.loads((train.TRAIN / "labels.json").read_text()),
        json.loads((train.TRAIN / "train_profiles.json").read_text()),
    )
    known_holdout(data, model)
    load = known_load(data, model)
    exp.cal.write(root / "known_load.csv", load)
    print("known-load LOO", table.summarize(load), flush=True)
    rows = []
    for split in ("teacher", "holdout"):
        series = test_prefix(split)
        for m in ("early_profile", "early_load", "late_oracle"):
            selected = [r for r in series if r["method"] == m]
            print(
                split,
                m,
                "gain",
                mean(r["gain"] for r in selected),
                "violations",
                sum(not r["safe"] for r in selected),
                flush=True,
            )
        rows.extend(series)
    exp.cal.write(root / "prefix.csv", rows)


if __name__ == "__main__":
    run()
