"""Counterfactual teacher supervision followed by exact policy gradients on stopping trees."""

import json
from statistics import mean

import numpy as np
import servegen_v15 as run
import torch
import torch.nn.functional as F
import train_servegen_v14 as prev

from src.serving.schedule.policy import release_actor as actor

exp = run.exp
ZERO = {"gain": 0.0, "safe": True, "p99_pct": 0.0, "out_tps_pct": 0.0}
DIM = 8


def label(item):
    c, r = item["cost"], item["effect"]
    components = [
        -3 * c[k] / 1000 / c["scale"]
        for k in ("admitted", "deferred", "following", "prior")
    ]
    components.append(-0.5 * c["tail"] / 1000 / c["scale"])
    # The remaining contribution is exactly the change in active output rate.
    components.append(r["gain"] - sum(components))
    return np.array(
        [
            run.old.utility(r) / prev.SCALE,
            *[v / prev.SCALE for v in components],
            float(not r["safe"]),
        ]
    )


def samples(rows, profiles, variant, prior=None):
    prior = prior or json.loads((run.old.t.ROOT / "teacher.json").read_text())
    result = []
    for row in rows:
        profile = profiles[str(row["client"])]
        path = []
        # Realized return of following the frozen V14 policy after waiting.
        follow = np.zeros(DIM)
        for event in reversed(row["events"]):
            obs = event["obs"]
            x = actor.features(obs, profile, variant)
            y = np.vstack([follow, *[label(item) for item in event["labels"]]])
            path.append((x, y, [ZERO, *[item["effect"] for item in event["labels"]]]))
            n, _ = run.old.actor.decide(obs, profile, prior)
            follow = y[n].copy()
        result.append((row["client"], path[::-1]))
    return result


def exact_return(probs, rewards, lengths):
    # WAIT probability multiplies the value of the remaining suffix. All
    # immediate actions consume the single intervention budget.
    start = 0
    values = []
    for n in lengths:
        pt = probs[start : start + n]
        reach = torch.cumprod(torch.cat([pt.new_ones(1), pt[:-1, 0]]), dim=0)
        values.append(
            (reach[:, None] * pt[:, 1:] * rewards[start : start + n, 1:]).sum()
        )
        start += n
    if start != len(probs):
        raise ValueError("incomplete trajectory")
    return torch.stack(values).mean()


def train(data, variant):
    paths = [path for _, path in data if path]
    examples = [e for path in paths for e in path]
    xs = [e[0] for e in examples]
    dim = examples[0][1].shape[1]
    model = prev.init(np.vstack(xs))
    model.update(kind="release_v15", variant=variant)
    model["w2"] = np.random.default_rng(1501).normal(0, 0.05, (16, dim)).tolist()
    model["b2"] = [0.0] * dim
    x, mask = prev.batch(xs, model)
    y = torch.zeros((*mask.shape, dim), dtype=x.dtype)
    for i, (_, target, _) in enumerate(examples):
        y[i, : len(target)] = torch.from_numpy(target).clamp(-6, 6)
    sizes = [len(p) for p in paths]
    w = torch.tensor([1 / len(p) for p in paths for _ in p], dtype=x.dtype)
    w /= w.sum()
    target = F.softmax(y[:, :, 0].masked_fill(~mask, -1e6) / prev.TEMP, dim=1)
    params = prev.weights(model)
    opt = torch.optim.AdamW(params, lr=0.008, weight_decay=0.02)
    for _ in range(80):
        out, lp = prev.forward(x, mask, params)
        losses = F.smooth_l1_loss(out[:, :, :-1], y[:, :, :-1], reduction="none")
        risk = F.binary_cross_entropy_with_logits(
            out[:, :, -1], y[:, :, -1], reduction="none"
        )
        reg = losses[:, :, 0] + 0.25 * losses[:, :, 1:].sum(dim=2) + 0.5 * risk
        loss = (
            w
            * (
                (reg * mask).sum(dim=1) / mask.sum(dim=1)
                - 0.5 * (target * lp).sum(dim=1)
            )
        ).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    supervised = prev.export(model, params)
    with torch.no_grad():
        _, prior = prev.forward(x, mask, params)
    opt = torch.optim.Adam(params, lr=0.002)
    trace = []
    for epoch in range(12):
        _, lp = prev.forward(x, mask, params)
        objective = exact_return(lp.exp(), y[:, :, 0], sizes)
        kl = (w * (prior.exp() * (prior - lp)).sum(dim=1)).sum()
        opt.zero_grad()
        (-objective + 0.25 * kl).backward()
        backup = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():
            _, after = prev.forward(x, mask, params)
            divergence = (w * (prior.exp() * (prior - after)).sum(dim=1)).sum().item()
            trace.append(
                {
                    "epoch": epoch + 1,
                    "kl": divergence,
                    "expected": prev.SCALE
                    * exact_return(after.exp(), y[:, :, 0], sizes).item(),
                    "accepted": divergence <= 0.02,
                }
            )
            if divergence > 0.02:
                for p, v in zip(params, backup, strict=True):
                    p.copy_(v)
                break
    return {"pre": supervised, "pg": prev.export(model, params)}, trace


def score_paths(held, model):
    records = []
    for _, path in held:
        steps = []
        for x, _, effects in path:
            z = np.clip((x - model["center"]) / model["scale"], -4, 4)
            out = np.tanh(z @ model["w1"] + model["b1"]) @ model["w2"] + model["b2"]
            steps.append((out, effects))
        records.append(steps)
    return records


def execute(records, margin, risk):
    for out, eff in records:
        n = actor.choose(out, margin, risk)
        if n:
            return eff[n]
    return ZERO


def continuations():
    # Leaving out a client must exclude it from the WAIT policy as well.
    table = json.loads((run.old.t.ROOT / "teacher_map.json").read_text())
    data = [
        (
            r["client"],
            (
                prev.actor.features(e["obs"], r["profile"]),
                e["targets"],
                1 / len(r["events"]),
            ),
        )
        for r in table
        for e in r["events"]
    ]
    return {
        c: prev.fit([v for client, v in data if client != c])
        for c in sorted({c for c, _ in data})
    }


def tune(a, variant, rows, profiles, priors):
    data = samples(rows, profiles, variant)
    oof = {"pre": [], "pg": []}
    for c in sorted({c for c, _ in data}):
        fold = samples(
            [r for r in rows if r["client"] != c], profiles, variant, priors[c]
        )
        models, _ = train(fold, variant)
        for k, m in models.items():
            oof[k].extend(score_paths([s for s in data if s[0] == c], m))
    grid = []
    for stage, paths in oof.items():
        for margin in (0.0, 0.15, 0.35):
            for risk in (0.25, 0.4, 1.0):
                scores = [execute(path, margin, risk) for path in paths]
                grid.append(
                    {
                        "variant": variant,
                        "stage": stage,
                        "margin": margin,
                        "risk": risk,
                        "utility": mean(run.old.utility(e) for e in scores),
                        "gain": mean(e["gain"] for e in scores),
                        "breaches": sum(not e["safe"] for e in scores),
                        "acted": sum(e is not ZERO for e in scores),
                    }
                )
    models, trace = train(data, variant)
    print(variant, max(grid, key=lambda r: r["utility"]), flush=True)
    exp.cal.write(a.root / f"{variant}_cv.csv", grid)
    exp.cal.write(a.root / f"{variant}_pg.csv", trace)
    for stage, model in models.items():
        best = max((v for v in grid if v["stage"] == stage), key=lambda r: r["utility"])
        model.update(
            margin=best["margin"],
            risk=best["risk"],
            stage=stage,
            teacher=exp.sg.sha(a.root / "teacher.json"),
        )
        exp.cal.pin(a.root / f"{variant}_{stage}.json", model)
    return grid


def main(a):
    rows = json.loads((a.root / "teacher.json").read_text())
    profiles = json.loads((a.root / "profiles.json").read_text())
    priors = continuations()
    tune(a, "full", rows, profiles, priors)
    # Preserve the PG pilot launched before cross-fitting the continuation policy.
    model = json.loads((a.root / "full_pg.json").read_text())
    model.update(margin=0.35, risk=1.0)
    exp.cal.pin(a.root / "release.json", model)
    tune(a, "base", rows, profiles, priors)


if __name__ == "__main__":
    main(run.options())
