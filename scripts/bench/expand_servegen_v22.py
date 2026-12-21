"""Offline ablation of adding rolling V21 to the five-option policy map."""

import argparse
import json

import numpy as np
import report_servegen_v22 as report

train, study, sim = report.train, report.study, report.sim
exp, root, upper = train.exp, train.root, train.upper
MENU = (*upper.MENU, "Roll")
K = len(MENU)


def short():
    # One-swap cohorts allow exact reduction to a recorded ordinal.
    model = train.fit.load()
    for r, items in study.small("teacher"):
        for b, t in zip(r["items"], items, strict=True):
            t["branches"].append(
                next(
                    (
                        i + 1
                        for i, e in enumerate(b["events"])
                        if train.fit.actor.select(e["obs"], t["history"], model)
                    ),
                    0,
                )
            )
        yield train.unpack(dict(r, items=items, size=12), K)


def large(split):
    a = argparse.Namespace(root=root / split, source=exp.cal.ROOT, split=split)
    cases = sim.data(a)
    for c, w in cases.items():
        bank = {}
        for arm in MENU:
            key = "V20" if arm == "renew" else arm
            if split in ("teacher", "validation") and arm != "Roll":
                ref, _ = study.old.load(split)
                groups, events, sig = study.old.read(ref, c, w, arm)
                paths = [p for g in groups for p in g]
            else:
                paths, events, sig = report.native(a, c, w, key)
            gs = [paths[j : j + 36] for j in range(0, len(paths), 36)]
            bank[arm] = gs, events, sig
            if sig != bank["UB"][2]:
                raise ValueError("input drift")
            for j, g in enumerate(gs):
                if (
                    max(p["finish"] for p in g) >= (j + 1) * 10
                    or min(p["arrival"] for p in g) < j * 10
                ):
                    raise ValueError("not drained")
                ev = events[j]
                report.table.paired(
                    bank["UB"][0][j],
                    g,
                    next((e["t"] for e in ev if e["action"]), float("inf")),
                )
                if arm not in ("UB", "renew"):
                    first = bank["renew"][1][j]
                    if (
                        bool(ev) != bool(first)
                        or ev
                        and (
                            any(
                                ev[0][f] != first[0][f]
                                for f in ("t", "pair", "candidates")
                            )
                            or any(
                                ev[0]["obs"][f] != v for f, v in first[0]["obs"].items()
                            )
                        )
                    ):
                        raise ValueError("pre-selection drift")
        profiles = list(study.histories(bank["UB"][0]))
        for level in ("low", "high"):
            ids = [j for j, v in enumerate(w["levels"]) if v == level]
            paths = [[bank[m][0][j] for m in MENU] for j in ids]
            items = [
                {
                    "window": j,
                    "history": profiles[j],
                    "obs": bank["renew"][1][j][0]["obs"]
                    if bank["renew"][1][j]
                    else None,
                }
                for j in ids
            ]
            r = train.unpack(
                {
                    "client": c,
                    "level": level,
                    "size": 36,
                    "items": items,
                    "scores": study.targets(paths),
                },
                K,
            )
            yield r, paths
        print("matched", split, c, flush=True)


def select(r, model):
    result = []
    for b in r["items"]:
        if b["obs"] is None:
            result.append(0)
            continue
        x = upper.features(b["obs"], b["history"], model["context"])
        values = upper.design(x, model) @ np.asarray(model["weights"])
        values[0] += model["margin"]
        result.append(int(np.argmax(values)))
    return tuple(result)


def train_only():
    rows = list(short()) + [r for r, _ in large("teacher")]
    if len(rows) != 32 or {r["client"] for r in rows} != set(
        train.fit.sim.run.old.study.TEACHER
    ):
        raise ValueError("wrong six-option teacher")
    base = train.load()
    if base["steps"] != 0:
        raise ValueError("ablation should match the frozen supervised fit")
    model = train.train(rows, base["context"], base["steps"])
    model.update(
        margin=base["margin"],
        actions=list(MENU),
        frozen_base=exp.sg.sha(root / "actor.json"),
        lower=exp.sg.sha(root / "rolling" / "actor.json"),
    )
    exp.cal.pin(root / "six.json", model)


def report_split(split):
    model = json.loads((root / "six.json").read_text())
    if model["frozen_base"] != exp.sg.sha(root / "actor.json") or model[
        "lower"
    ] != exp.sg.sha(root / "rolling" / "actor.json"):
        raise ValueError("model changed")
    records = []
    for r, paths in large(split):
        s = r["scores"]
        gains = np.where(s["breaches"] == 0, s["gain"], -np.inf)
        plans = {
            "V22": train.choice(r, train.load()),
            "six": select(r, model),
            "Roll": (5,) * 4,
        }
        for limit in (5, 6):
            g = gains[(slice(limit),) * 4]
            plans["bound" + str(limit)] = np.unravel_index(g.argmax(), g.shape)
            plans["fixed" + str(limit)] = (
                max(range(limit), key=lambda i: g[(i,) * 4]),
            ) * 4
        base = report.audit.score([b[0] for b in paths])
        for name, plan in plans.items():
            score = report.audit.score([b[i] for b, i in zip(paths, plan, strict=True)])
            effect = report.table.difference(score, base)
            if abs(effect["gain"] - s["gain"][plan]) > 1e-8:
                raise ValueError("pooled outcome mismatch")
            records.append(
                dict(
                    source=split,
                    client=r["client"],
                    level=r["level"],
                    method=name,
                    choice=" ".join(map(str, plan)),
                    **score,
                    **effect,
                )
            )
    exp.cal.write(root / split / "expanded.csv", records)
    if split != "teacher":
        for rec in report.read(split + "/cells.csv"):
            if rec["method"] in ("Roll", "V22"):
                match = next(
                    s
                    for s in records
                    if all(str(s[k]) == rec[k] for k in ("client", "level", "method"))
                )
                if any(
                    abs(float(rec[k]) - match[k]) > 1e-8
                    for k in (*report.audit.METRICS, *report.audit.STAGES)
                ):
                    raise ValueError("branch reconstruction mismatch")
    for name in plans:
        rows = [v for v in records if v["method"] == name]
        print(
            split,
            name,
            round(np.mean([v["gain"] for v in rows]), 6),
            sum(not v["safe"] for v in rows),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=("teacher", "validation", "unseen", "train"), required=True
    )
    split = p.parse_args().split
    if split == "train":
        train_only()
    else:
        report_split(split)
