"""Causal histories and mapped lower-policy outcomes on V20/V21 native branches."""

import json
from statistics import mean

import numpy as np
import servegen_v22 as sim

from src.serving.schedule.policy import strategy_map as upper

root, fit, exp = sim.root, sim.fit, sim.exp
MENU = upper.MENU
old = sim.old
PRIOR = fit.root.parent / "servegen_v16" / "comparison" / "external_profile.json"


def shared():
    return json.loads(PRIOR.read_text())


def histories(groups):
    history = []
    prior = shared()
    for group in groups:
        yield upper.rolling(history, prior)
        history = upper.append_window(
            history, [(r["x"], r["y"]) for r in group if r["y"] > 1]
        )


def ordinal(events, rule, base):
    vetoed = False
    for i, e in enumerate(events):
        obs = dict(e["obs"], vetoed=vetoed)
        if fit.actor.select(obs, {}, base):
            if rule != "UB" and fit.actor.permit(obs, rule):
                return i + 1
            vetoed = True
    return 0


def small(split):
    cases = json.loads((fit.sim.run.ROOT / split / "streams.json").read_text())
    profiles = {}
    for c, w in cases.items():
        g = [{"x": r["input_tokens"], "y": r["output_tokens"]} for r in w["rows"]]
        profiles[int(c)] = list(
            histories([g[i : i + 12] for i in range(0, len(g), 12)])
        )
    base = fit.train.load()
    for r in fit.enrich(split):
        items = r["items"]
        rows = []
        for item in items:
            events = item["events"]
            mapping = [ordinal(events, m, base) for m in MENU]
            rows.append(
                {
                    "window": item["window"],
                    "history": profiles[r["client"]][item["window"]],
                    "obs": events[0]["obs"] if events else None,
                    "branches": mapping,
                }
            )
        yield r, rows


def history_comparison(split, groups):
    model = fit.load()
    out = []
    for r, rows in groups:
        if r["items"][0]["window"] < exp.WARM:
            continue
        for name in ("customer", "shared", "rolling"):
            choices = []
            for b, row in zip(r["items"], rows, strict=True):
                p = {
                    "customer": r["profile"],
                    "shared": shared(),
                    "rolling": row["history"],
                }[name]
                choices.append(
                    next(
                        (
                            i + 1
                            for i, e in enumerate(b["events"])
                            if fit.actor.select(e["obs"], p, model)
                        ),
                        0,
                    )
                )
            idx = r["lookup"][tuple(choices)]
            out.append(
                dict(
                    source=split,
                    client=r["client"],
                    level=r["level"],
                    method=name,
                    choice=" ".join(map(str, choices)),
                    swaps=sum(k > 0 for k in choices),
                    **{k: float(v[idx]) for k, v in r["scores"].items()},
                )
            )
    exp.cal.write(root / (split + "_history.csv"), out)
    for name in ("customer", "shared", "rolling"):
        selected = [r for r in out if r["method"] == name]
        print(
            split,
            name,
            sum(r["swaps"] for r in selected),
            mean(r["gain"] for r in selected),
            sum(r["breaches"] for r in selected),
            flush=True,
        )


def targets(groups):
    n = len(groups)
    idx = np.indices(tuple(map(len, groups))).reshape(n, -1)
    y = np.hstack(
        [
            np.array([[r["e2e"] for r in arm] for arm in arms])[a]
            for arms, a in zip(groups, idx, strict=True)
        ]
    )
    busy = sum(
        np.array(
            [max(r["finish"] for r in g) - min(r["arrival"] for r in g) for g in arms]
        )[a]
        for arms, a in zip(groups, idx, strict=True)
    )
    req = [r for arms in groups for r in arms[0]]
    scale = mean(r["x"] + r["y"] for r in req) / 250
    tps = sum(r["y"] for r in req) / busy
    tail = np.percentile(y, 99, axis=1)
    reward = -(3 * y.mean(axis=1) + 0.5 * tail) / scale + 0.5 * tps / 1000
    gain = reward - reward[0]
    p99 = 100 * (tail / tail[0] - 1)
    loss = 100 * (1 - tps / tps[0])
    bad = (p99 > 1 + 1e-9) | (loss > 1 + 1e-9)
    return {
        "gain": gain,
        "utility": gain
        - 0.02 * bad
        - 0.002 * (np.maximum(0, p99 - 1) + np.maximum(0, loss - 1)),
        "breaches": bad.astype(int),
        "e2e_pct": 100 * (y.mean(axis=1) / y[0].mean() - 1),
        "p99_pct": p99,
        "out_tps_pct": -loss,
    }


def large(split):
    a, cases = old.load(split)
    for c, w in cases.items():
        if w["split"] != split:
            raise ValueError("split mismatch")
        bank = {m: old.read(a, c, w, m) for m in MENU}
        if len({b[2] for b in bank.values()}) != 1:
            raise ValueError("different inputs")
        profile = list(histories(bank["UB"][0]))
        for level in sim.sim.SCALES:
            ids = [j for j, v in enumerate(w["levels"]) if v == level]
            items = []
            for j in ids:
                events = bank["renew"][1][j]
                for m in MENU[2:]:
                    if events[:1] != bank[m][1][j][:1] and (
                        not events or events[0]["obs"] != bank[m][1][j][0]["obs"]
                    ):
                        raise ValueError("different first event")
                items.append(
                    {
                        "window": j,
                        "history": profile[j],
                        "obs": events[0]["obs"] if events else None,
                    }
                )
            scores = targets([[bank[m][0][j] for m in MENU] for j in ids])
            yield {
                "client": c,
                "level": level,
                "items": items,
                "scores": scores,
                "size": 36,
            }


def prepare():
    groups = list(small("teacher"))
    history_comparison("teacher", groups)
    records = []
    for r, rows in groups:
        records.append(
            {
                "client": r["client"],
                "level": r["level"],
                "items": rows,
                "size": 12,
                "scores": {k: v.tolist() for k, v in r["scores"].items()},
                "actions": r["actions"].tolist(),
            }
        )
    print("adding 36-request teacher paths", flush=True)
    for r in large("teacher"):
        records.append(dict(r, scores={k: v.tolist() for k, v in r["scores"].items()}))
    exp.cal.pin(root / "map.json", records)
    print(len(records), "groups", flush=True)


if __name__ == "__main__":
    prepare()
