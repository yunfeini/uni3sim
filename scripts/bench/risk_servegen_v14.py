"""Post-hoc risk veto. Fit and choose the boundary only on teacher customers."""

import json

import numpy as np
import report_servegen_v14 as report

audit, exp, t = report.audit, report.exp, report.t


def probability(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def design(x, model):
    z = np.clip((x - model["center"]) / model["scale"], -4, 4)
    return np.column_stack([np.ones(len(x)), z])


def fit(x, y):
    model = {
        "center": x.mean(axis=0).tolist(),
        "scale": x.std(axis=0).clip(0.05).tolist(),
    }
    z = design(x, model)
    reg = 10 * np.eye(z.shape[1])
    reg[0, 0] = 0
    beta = np.zeros(z.shape[1])
    for _ in range(20):
        p = probability(z @ beta)
        curvature = z.T @ ((p * (1 - p))[:, None] * z) + reg
        step = np.linalg.solve(curvature, z.T @ (p - y) + reg @ beta)
        beta -= step
        if np.linalg.norm(step) < 1e-9:
            break
    model["weights"] = beta.tolist()
    return model


def predict(x, model):
    return probability(design(x, model) @ model["weights"])


def train(a):
    rows = json.loads((a.root / "teacher_map.json").read_text())
    xs, ys, clients = [], [], []
    for row in rows:
        features = [
            audit.actor.features(e["obs"], row["profile"]) for e in row["events"]
        ]
        for arm in row["arms"]:
            if arm["defer"]:
                xs.append(features[arm["index"]][arm["defer"]])
                ys.append(float(not arm["safe"]))
                clients.append(row["client"])
    x, y, c = np.vstack(xs), np.array(ys), np.array(clients)
    oof = np.zeros_like(y)
    for i in np.unique(c):
        mask = c == i
        oof[mask] = predict(x[mask], fit(x[~mask], y[~mask]))
    # Largest accepted set with <=20% observed breaches in client-held-out
    # predictions. No validation or live rewards enter this threshold.
    valid = [float(v) for v in np.unique(oof) if y[oof <= v].mean() <= 0.2]
    model = fit(x, y)
    threshold = max(valid, default=0.0)
    model.update(
        threshold=threshold,
        oof_retained=int((oof <= threshold).sum()),
        oof_breaches=int(y[oof <= threshold].sum()),
        n=len(y),
        breaches=int(y.sum()),
    )
    exp.cal.pin(a.root / "risk.json", model)
    return model


def replay(a, methods):
    model = train(a)
    rows = []
    events = []
    for c, w in audit.live.additional(a).items():
        if w["split"] != "fresh":
            continue
        ref = audit.long_run(a, c, w, "SA")
        ub = audit.long_run(a, c, w, "UB")
        if ref[2] != ub[2]:
            raise ValueError("unpaired comparison")
        for m in methods:
            selected = list(ref[0])
            accepted = {}
            profile = audit.live.policy(a, c, m)["profile"]
            for j, g, obs, (k, n), _ in audit.paired(a, c, w, m, ref):
                if j < exp.WARM or not n:
                    continue
                risk = float(predict(audit.actor.features(obs[-1], profile), model)[n])
                allow = risk <= model["threshold"]
                b = audit.audit.score([ref[0][j]])
                s = audit.audit.score([g])
                events.append(
                    {
                        "client": c,
                        "method": m,
                        "j": j,
                        "risk": risk,
                        "accepted": allow,
                        "breach": not audit.bound.allowed(s, b),
                        "gain": s["reward"] - b["reward"],
                    }
                )
                if allow:
                    selected[j] = g
                    accepted[j] = k
            for label, base in [("SA", ref[0]), ("UB", ub[0])]:
                for level in ("high", "low"):
                    periods = [
                        j
                        for j in range(exp.WARM, exp.WINDOWS)
                        if w["levels"][j] == level
                    ]
                    s = audit.audit.score([selected[j] for j in periods])
                    b = audit.audit.score([base[j] for j in periods])
                    rows.append(
                        dict(
                            client=c,
                            method=m + "/" + label,
                            level=level,
                            acted=sum(j in accepted for j in periods),
                            later=sum(accepted.get(j, 0) > 0 for j in periods),
                            safe=audit.bound.allowed(s, b),
                            **audit.bound.effect(s, b),
                        )
                    )
    exp.cal.write(a.root / "veto_events.csv", events)
    exp.cal.write(a.root / "veto.csv", report.summarize(rows, True))


if __name__ == "__main__":
    a = t.options()
    replay(a, ["teacher"] if a.methods == "teacher" else ["teacher", "ppo"])
