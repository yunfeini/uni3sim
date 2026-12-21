"""Check exact replay, fit discrete action advantages with client-held-out tuning."""

import ceiling_servegen_v12 as bound
import gauss8_servegen_v12 as gauss
import live_servegen_v13 as live
import numpy as np
import subset_actor as actor

trial = live.trial
exp = trial.exp
audit = trial.audit
EPS = trial.EPS
TARGETS = ("gain", "e2e_pct", "p99_pct", "out_tps_pct")


def verify(base, branch, members, subset):
    t = (
        base[members[0]]["p_start"] - base[0]["arrival"]
        if members and subset
        else float("inf")
    )
    if subset and trial.event(base) != members:
        raise ValueError("unexpected dispatch")
    for i, (b, p) in enumerate(zip(base, branch, strict=True)):
        if (b["x"], b["y"]) != (p["x"], p["y"]):
            raise ValueError("length mismatch")
        for k in ("arrival", "p_start", "p_end", "handoff", "finish"):
            before = b[k] - base[0]["arrival"]
            after = p[k] - branch[0]["arrival"]
            if (k == "arrival" or min(before, after) < t - EPS) and abs(
                after - before
            ) > EPS:
                raise ValueError(("prefix or control drift", i, k, before, after))
            if (
                k == "p_start"
                and i in members
                and (
                    (i in subset and after <= t + EPS)
                    or (i not in subset and abs(after - before) > EPS)
                )
            ):
                raise ValueError(("wrong admission", i, subset, t, after))


def observations(a, c, w):
    ds, rows, spec = live.stream(a, c, w)
    groups, pools, _ = audit.read(live.observe_root(a, c), ds, "A", rows, spec)
    events = pools["prefill-0"]["phase_gate"]["subset_events"]
    results = {}
    for k, (level, g) in enumerate(zip(("high", "low"), groups, strict=True)):
        m = trial.event(g)
        current = [e for e in events if e["window"] == k]
        if len(current) != int(bool(m)):
            raise ValueError((c, level, "native trigger mismatch", m, current))
        obs = None
        if current:
            e = current[0]
            obs = e["obs"]
            if (
                e["held"]
                or e["candidates"] != [g[i]["request_id"] for i in m]
                or abs(e["t"] - g[m[0]]["p_start"]) > EPS
                or obs["prompt"] != [g[i]["x"] for i in m]
                or any(
                    abs(age - g[i]["p_wait"]) > EPS
                    for age, i in zip(obs["wait"], m, strict=True)
                )
            ):
                raise ValueError(("observation drift", c, level, e, m))
        results[level] = (g, obs)
    return results


def dataset(a, data, profiles, split):
    seen = {}
    records = []
    for c, l, g, m in trial.cases(
        a, {c: w for c, w in data.items() if w["split"] == split}
    ):
        if c not in seen:
            seen[c] = observations(a, c, data[c])
        control, obs = seen[c][l]
        ds, rows, spec = trial.probe(a, c, l, g, m)
        groups, _, _ = audit.read(a.root, ds, "A", rows, spec)
        base = groups[0]
        for repeat in [g, control, groups[-1]]:
            verify(base, repeat, m, ())
        outcomes = {}
        for subset, branch in zip([(), *trial.actions(m)], groups[:-1], strict=True):
            verify(base, branch, m, subset)
            key = tuple(m.index(i) for i in subset)
            s = audit.score([branch])
            b = s if not key else outcomes[()]
            outcomes[key] = dict(**s, **bound.effect(s, b), safe=bound.allowed(s, b))
        records.append(
            {
                "client": c,
                "level": l,
                "members": m,
                "obs": obs,
                "profile": profiles[c],
                "outcomes": outcomes,
            }
        )
    return records


def design(rows, variant):
    for r in rows:
        if not r["obs"]:
            continue
        options, x = actor.candidates(r["obs"], r["profile"], variant)
        y = np.array([[r["outcomes"][k][t] for t in TARGETS] for k in options])
        yield r["client"], x, y


def fit(samples, alpha, variant):
    # A wide batch should not outweigh a narrow one just because it has more masks.
    weights = np.concatenate([np.full(len(x), 1 / len(x)) for _, x, _ in samples])
    x, y = [np.vstack([s[i] for s in samples]) for i in (1, 2)]
    center, bias = [np.average(v, axis=0, weights=weights) for v in (x, y)]
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    scale[scale < 1e-7] = 1.0
    z = (x - center) / scale
    zw = z.T * weights
    coef = np.linalg.solve(zw @ z + alpha * np.eye(z.shape[1]), zw @ (y - bias))
    return {
        "variant": variant,
        "alpha": alpha,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": coef.tolist(),
        "bias": bias.tolist(),
    }


def tune(records, variant):
    samples = list(design(records, variant))
    clients = {s[0] for s in samples}
    sweep = []
    for alpha in (1.0, 10.0, 100.0):
        folds = {
            c: fit([s for s in samples if s[0] != c], alpha, variant)
            for c in sorted(clients)
        }
        preds = [actor.predict(x, folds[c]) for c, x, _ in samples]
        for guard in (True,) if variant == "width" else (True, False):
            for margin in (0.0, 0.005, 0.015):
                gains = []
                for (_, x, y), pred in zip(samples, preds, strict=True):
                    idx = actor.choose(range(1, len(x) + 1), pred, guard, margin)
                    gains.append(y[idx - 1] if idx else np.zeros(len(TARGETS)))
                gains = np.array(gains)
                breaches = int(((gains[:, 2] > 1) | (gains[:, 3] < -1)).sum())
                sweep.append(
                    {
                        "variant": variant,
                        "alpha": alpha,
                        "guard": guard,
                        "margin": margin,
                        "gain": float(gains[:, 0].sum() / len(records)),
                        "breaches": breaches,
                        "acted": int(np.count_nonzero(gains[:, 0])),
                        "objective": float(
                            (gains[:, 0].sum() - 0.02 * breaches) / len(records)
                        ),
                    }
                )
    best = max(sweep, key=lambda r: r["objective"])
    model = fit(samples, best["alpha"], variant)
    model.update(guard=best["guard"], margin=best["margin"])
    return model, sweep


def profile(meta):
    return {
        k: {name: meta[k][name] for name in ("means", "variances", "weights", "log_q")}
        for k in ("prefill", "decode")
    }


def teacher(a, data, profiles):
    train = dataset(a, data, profiles, "teacher")
    models = {}
    cv = []
    for v in ("local", "queue", "full"):
        models[v], sweep = tune(train, v)
        cv.extend(sweep)
        print(max(sweep, key=lambda r: r["objective"]))
    exp.cal.write(a.root / "cv.csv", cv)
    exp.cal.pin(
        a.root / "teacher_map.json",
        [
            {
                "client": r["client"],
                "level": r["level"],
                "obs": r["obs"],
                "profile": r["profile"],
                "actions": [dict(held=k, **s) for k, s in r["outcomes"].items()],
            }
            for r in train
        ],
    )
    exp.cal.pin(
        a.root / "frozen.json",
        {
            "models": models,
            "targets": TARGETS,
            "teacher_sha": exp.sg.sha(a.root / "teacher_map.json"),
            "policies": {
                c: {"model": models["full"], "profile": profiles[c]}
                for c, w in data.items()
                if w["split"] == "validation"
            },
        },
    )
    width, sweep = tune(train, "width")
    print(max(sweep, key=lambda r: r["objective"]))
    exp.cal.write(a.root / "width_cv.csv", sweep)
    exp.cal.pin(a.root / "width.json", width)
    return train, models


def prepare(a):
    if a.clients:
        raise ValueError("training and reporting require the entire split")
    data = exp.prepare(a)
    profiles = {c: profile(p) for c, p in gauss.profiles(a, data).items()}
    return data, profiles


if __name__ == "__main__":
    a = trial.options()
    teacher(a, *prepare(a))
