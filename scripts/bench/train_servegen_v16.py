"""Train an event actor with paired waiting-cost targets and exact policy gradients."""

import json
from itertools import product
from statistics import mean

import numpy as np
import teacher_servegen_v16 as teacher
import train_servegen_v15 as pg

from src.serving.schedule.policy import delay_actor as actor

exp, old = teacher.exp, teacher.old


def fit_time(times, omit=None):
    fit = [r for r in times if r["client"] != omit]
    return np.linalg.lstsq(
        [actor.basis(r["tokens"]) for r in fit], [r["ms"] for r in fit], rcond=None
    )[0].tolist()


def label(item):
    # Keep separate targets for the two competing groups. Earlier running
    # requests rarely change, so use their auxiliary head for P waiting.
    y = pg.label(item)
    y[4] = -3 * item["p_cost"]["held"] / 1000 / item["cost"]["scale"] / pg.prev.SCALE
    y[6] = (
        -3 * item["p_cost"]["following"] / 1000 / item["cost"]["scale"] / pg.prev.SCALE
    )
    return y


def samples(data, coef, prior):
    out = []
    for r in data["trees"]:
        profile = data["profiles"][str(r["client"])]
        path = []
        follow = np.zeros(pg.DIM)
        for event in reversed(r["events"]):
            obs = event["obs"]
            features = actor.features(obs, profile, coef)
            y = np.vstack([follow, *[label(item) for item in event["labels"]]])
            path.append(
                (features, y, [pg.ZERO, *[l["effect"] for l in event["labels"]]])
            )
            n, _ = old.actor.decide(obs, profile, prior)
            follow = y[n].copy()
        out.append((r["client"], path[::-1]))
    return out


def execute(path, model):
    for x, _, rewards in path:
        values = actor.scores(x, model)
        n = int(values[1:].argmax()) + 1
        if values[n] > max(0.0, values[0]) + model["margin"]:
            return rewards[n]
    return pg.ZERO


def grid():
    for tail, wait in product((0.0, 0.25, 1.0, 2.0), (0.0, 0.5, 1.0, 2.0)):
        yield {"stage": "delay", "tail": tail, "wait": wait, "margin": 0.0}
    for stage, margin in product(("pre", "pg"), (0.0, 0.15, 0.35, 0.6)):
        yield {"stage": stage, "margin": margin}


def score(hyp, rows):
    return {
        "stage": hyp["stage"],
        "tail": hyp.get("tail"),
        "wait": hyp.get("wait"),
        "margin": hyp["margin"],
        "gain": mean(r["gain"] for r in rows),
        "utility": mean(old.utility(r) for r in rows),
        "breaches": sum(not r["safe"] for r in rows),
        "acted": sum(r is not pg.ZERO for r in rows),
    }


def build(config, models, coef, a):
    return dict(
        models.get(config["stage"], {}),
        **config,
        kind="delay_v16",
        coef=coef,
        training=exp.sg.sha(a.root / "training.json"),
    )


def main(a):
    data = json.loads((a.root / "training.json").read_text())
    choices = list(grid())
    scores = [[] for _ in choices]
    check = []
    prior = pg.continuations()
    for c, policy in prior.items():
        coef = fit_time(data["times"], c)
        rows = samples(data, coef, policy)
        train = [r for r in rows if r[0] != c]
        hold = [p for client, p in rows if client == c]
        models, _ = pg.train(train, "delay")
        for i, h in enumerate(choices):
            model = build(h, models, coef, a)
            scores[i].extend(execute(p, model) for p in hold)
        for r, path in zip(
            [r for r in data["trees"] if r["client"] == c], hold, strict=True
        ):
            for event, (x, _, _) in zip(r["events"], path, strict=True):
                for n, item in enumerate(event["labels"], 1):
                    target = item["p_cost"]
                    check.append(
                        {
                            "client": c,
                            "level": r["level"],
                            "actual": target["start"],
                            "pred": x[n, 11],
                            "linear": 1000
                            * sum(sorted(event["obs"]["prompt"])[:-n])
                            / 30000
                            + 2,
                            "held": target["held"],
                            "held_pred": x[n, 3],
                            "following": target["following"],
                            "following_pred": x[n, 4],
                        }
                    )
    results = [score(h, r) for h, r in zip(choices, scores, strict=True)]
    exp.cal.write(a.root / "cv.csv", results)
    exp.cal.write(a.root / "timing.csv", check)
    coef = fit_time(data["times"])
    inputs = samples(data, coef, json.loads((old.t.ROOT / "teacher.json").read_text()))
    models, trace = pg.train(inputs, "delay")
    exp.cal.write(a.root / "pg.csv", trace)
    for stage in ("delay", "pre", "pg", "actor"):
        best = max(
            (
                i
                for i, h in enumerate(choices)
                if (h["stage"] != "delay" if stage == "actor" else h["stage"] == stage)
            ),
            key=lambda i: results[i]["utility"],
        )
        print(stage, results[best], flush=True)
        exp.cal.pin(a.root / f"{stage}.json", build(choices[best], models, coef, a))


if __name__ == "__main__":
    main(teacher.options())
