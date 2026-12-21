"""First-proposal agreement calibrated on leave-client-out teacher outcomes."""

import json

import train_servegen_v17 as train

from src.serving.schedule.policy import risk_actor as actor

pg, prev, old, exp = train.pg, train.prev, train.old, train.exp


def configs():
    yield {"unanimous": True, "penalty": 0.0, "floor": 0.0}
    for penalty in (0.0, 0.5, 1.0):
        for floor in (0.0, 0.15, 0.35):
            yield {"unanimous": False, "penalty": penalty, "floor": floor}


def first(path, models):
    for x, _, r in path:
        a = actor.proposal(x[:, :30], models[0])
        b = actor.proposal(x, models[1])
        if a[0] or b[0]:
            return a, b, r
    return None


def effect(event, cfg):
    if event is None:
        return pg.ZERO
    a, b, rewards = event
    n, _ = actor.agree(a, b, cfg)
    return rewards[n]


def fit(a):
    data = json.loads((train.SOURCE / "training.json").read_text())
    events = []
    for c, prior in pg.continuations().items():
        coef = prev.fit_time(data["times"], c)
        models = []
        for prepare in (prev.samples, train.samples):
            rows = prepare(data, coef, prior)
            policy, _ = pg.train([r for r in rows if r[0] != c], "risk")
            models.append(dict(policy["pg"], stage="pg", margin=0.0))
        events.extend(first(path, models) for client, path in rows if client == c)
    scores = []
    for cfg in configs():
        score = prev.score(
            {"stage": "committee", "margin": cfg["floor"]},
            [effect(e, cfg) for e in events],
        )
        scores.append({**cfg, **score})
    best = max(
        range(len(scores)), key=lambda i: (scores[i]["utility"], -scores[i]["breaches"])
    )
    exp.cal.write(a.root / "committee_cv.csv", scores)
    models = [
        json.loads((p / f).read_text())
        for p, f in ((train.SOURCE, "pg.json"), (a.root, "risk.json"))
    ]
    if any(m["stage"] != "pg" or m["margin"] for m in models):
        raise ValueError("unexpected constituent policy")
    artifact = {
        "kind": "committee_v17",
        "models": models,
        "config": list(configs())[best],
    }
    exp.cal.pin(a.root / "committee.json", artifact)
    print("committee selected", scores[best], flush=True)


if __name__ == "__main__":
    fit(train.study.options())
