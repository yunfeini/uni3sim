"""Evaluate frozen policies on drained branch maps. No external data."""

import numpy as np
import train_servegen_v22 as train

study, root, exp = train.study, train.root, train.exp


def best(r):
    scores = r["scores"]
    gain = np.where(scores["breaches"] == 0, scores["gain"], -np.inf)
    return np.unravel_index(gain.argmax(), gain.shape)


def records(split):
    if split == "validation":
        for r in study.large(split):
            yield dict(
                r,
                scores={
                    k: v.reshape((train.K,) * len(r["items"]))
                    for k, v in r["scores"].items()
                },
            )
        return
    rows = list(study.small(split))
    study.history_comparison(split, rows)
    for r, items in rows:
        if r["items"][0]["window"] < exp.WARM:
            continue
        yield train.unpack(dict(r, items=items, size=12))


def replay(split):
    model = train.load()
    data = []
    for r in records(split):
        k = len(r["items"])
        fixed = {m: (i,) * k for i, m in enumerate(train.MENU)}
        candidate = train.choice(r, model)
        cond = [plan for plan in fixed.values() if r["scores"]["breaches"][plan] == 0]
        optimum = max(cond, key=lambda p: r["scores"]["gain"][p])
        plans = dict(fixed, V22=candidate, fixed=optimum, bound=best(r))
        for name, plan in plans.items():
            data.append(
                dict(
                    source=split,
                    client=r["client"],
                    level=r["level"],
                    method=name,
                    choice=" ".join(map(str, plan)),
                    **train.outcome(r, plan),
                )
            )
    exp.cal.write(root / (split + "_replay.csv"), data)
    for name in plans:
        sub = [r for r in data if r["method"] == name]
        print(
            split,
            name,
            round(np.mean([r["gain"] for r in sub]), 6),
            sum(r["breaches"] for r in sub),
            flush=True,
        )


if __name__ == "__main__":
    for split in ("holdout", "fresh", "new", "validation"):
        replay(split)
