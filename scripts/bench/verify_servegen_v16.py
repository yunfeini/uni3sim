"""Verify the binary gate against its matched replay and attribute the PG changes."""

import csv
from itertools import combinations
from math import comb

import numpy as np
import report_servegen_v16 as report

run, old, audit = report.run, report.old, report.audit


def attribute(before, after, ids, changes):
    """Average the marginal effect of changing a single period in all orders."""

    def score(use):
        return audit.score([after[j] if j in use else before[j] for j in ids])

    keys = ("reward", "e2e", "p99", "out_tps")
    out = []
    for j in changes:
        values = dict.fromkeys(keys, 0.0)
        other = [k for k in changes if k != j]
        for size in range(len(changes)):
            weight = 1 / (len(changes) * comb(len(other), size))
            for subset in combinations(other, size):
                s = score((*subset, j))
                b = score(subset)
                for k in keys:
                    values[k] += weight * (s[k] - b[k])
        out.append(dict(j=j, **values))
    b, s = score([]), score(ids)
    for k in keys:
        if abs(sum(v[k] for v in out) - s[k] + b[k]) > 1e-7:
            raise ValueError("unexplained metric change")
    return out


def explain(a):
    with (a.root / "steps.csv").open() as f:
        actions = {
            (int(r["client"]), int(r["j"]), r["method"]): (
                int(r["index"]),
                int(r["count"]),
            )
            for r in csv.DictReader(f)
        }
    effects = []
    for c, w in run.data(a).items():
        before, after = [report.read(a, c, w, m)[0] for m in ("actor", "pg")]
        for level in ("high", "low"):
            ids = [
                i
                for i in range(run.exp.WARM, run.exp.WINDOWS)
                if w["levels"][i] == level
            ]
            changes = [i for i in ids if actions[c, i, "actor"] != actions[c, i, "pg"]]
            for r in attribute(before, after, ids, changes):
                j = r["j"]
                effects.append(
                    dict(
                        client=c,
                        level=level,
                        pre=actions[c, j, "actor"],
                        pg=actions[c, j, "pg"],
                        **r,
                    )
                )
    run.exp.cal.write(a.root / "changes.csv", effects)


def verify(a):
    with (a.root / "cells.csv").open() as f:
        cells = {
            (int(r["client"]), r["level"]): r
            for r in csv.DictReader(f)
            if r["method"] == "gate_pg/UB"
        }
    tested = []
    for c, w in run.data(a).items():
        records = {
            m: report.read(a, c, w, m) for m in ("SA", "UB", "v14", "release", "gated")
        }
        if len({v[2] for v in records.values()}) != 1:
            raise ValueError("different request streams")
        paths, pools, _, cfg = records["gated"]
        log = pools["prefill-0"]["phase_gate"]["subset_events"]
        for j, (b, g) in enumerate(zip(records["SA"][0], paths, strict=True)):
            states, action = old.verify_native(b, g, log, j, policy=cfg)
            retired = False
            for state, members in zip(states, old.t.events(b)):
                report.prev.check(state, b, members)
                if state["retired"] != retired:
                    raise ValueError("gate forgot a rejection")
                retired = retired or bool(state["offers"])
            if j < run.exp.WARM:
                continue
            level = w["levels"][j]
            row = cells[c, level]
            index = w["levels"][run.exp.WARM : j].count(level)
            chosen = row["source"].split()[index]
            matched = records[chosen][0][j]
            old.old.verify(matched, g, (), ())
            for k in (*audit.STAGES, "e2e", "ttft", "tpot"):
                np.testing.assert_allclose(
                    np.asarray([p[k] for p in matched], float),
                    np.asarray([p[k] for p in g], float),
                    atol=1e-8,
                    rtol=0,
                    equal_nan=True,
                )
            tested.append(
                {
                    "client": c,
                    "j": j,
                    "level": level,
                    "source": chosen,
                    "index": action[0],
                    "held": action[1],
                }
            )
        for level in ("high", "low"):
            ids = [
                i
                for i in range(run.exp.WARM, run.exp.WINDOWS)
                if w["levels"][i] == level
            ]
            s, b = [
                audit.score([records[m][0][i] for i in ids]) for m in ("gated", "UB")
            ]
            for key, value in old.bound.effect(s, b).items():
                if abs(value - float(cells[c, level][key])) > 1e-7:
                    raise ValueError(("gate metric mismatch", c, level, key))
        print("verified gate", c, flush=True)
    run.exp.cal.write(a.root / "gated_paths.csv", tested)


if __name__ == "__main__":
    args = run.teacher.options()
    if args.methods == "changes":
        explain(args)
    else:
        verify(args)
