"""Matched short-tree ceilings and held-out long-run actor comparisons."""

import json
from statistics import mean

import audit_servegen_v14 as audit
import view_servegen_v14 as viewer

t, exp, live, actor, bound = audit.t, audit.exp, audit.live, audit.actor, audit.bound
metrics = ("gain", *(m + "_pct" for m in audit.audit.METRICS))


def picks(obs, values, models, profile, width):
    wide = next((i for i, o in enumerate(obs) if len(o["prompt"]) >= 3), -1)

    def oracle(f):
        return max(
            (k for k, r in values.items() if k == t.WAIT or f(k, r)),
            key=lambda k: round(values[k]["gain"], 10),
        )

    p = {
        "first_wide": oracle(lambda k, r: k[0] == wide),
        "first": oracle(lambda k, r: k[0] == 0),
        "later_wide": oracle(lambda k, r: len(obs[k[0]]["prompt"]) >= 3),
        "any": oracle(lambda k, r: True),
        "safe_any": oracle(lambda k, r: r["safe"]),
    }
    held = audit.old.actor.select(obs[wide], profile, width) if wide >= 0 else ()
    p["width"] = (wide, len(held)) if held else t.WAIT
    for name, model in models.items():
        # Remove only the learned continuation value, retaining the option
        # to avoid negative interventions and reconsider later.
        p[name + "_myopic"] = t.WAIT
        for i, o in enumerate(obs):
            scores = actor.predict(o, profile, model)[1:, 0]
            if scores.max() > model["margin"]:
                p[name + "_myopic"] = i, int(scores.argmax()) + 1
                break
        p[name] = p[name + "_first"] = t.WAIT
        for i, o in enumerate(obs):
            n, _ = actor.decide(o, profile, model)
            if n:
                p[name] = i, n
                if not i:
                    p[name + "_first"] = i, n
                break
    return p


def summarize(rows, by_level=False):
    out = []
    for method in dict.fromkeys(r["method"] for r in rows):
        for level in ["all", "high", "low"] if by_level else ["all"]:
            sub = [
                r
                for r in rows
                if r["method"] == method and (r["level"] == level or level == "all")
            ]
            out.append(
                dict(
                    method=method,
                    level=level,
                    cells=len(sub),
                    wins=sum(r["gain"] > 1e-8 for r in sub),
                    acted=sum(r["acted"] for r in sub),
                    later=sum(r["later"] for r in sub),
                    breaches=sum(not r["safe"] for r in sub),
                    **{k: mean(r[k] for r in sub) for k in metrics},
                )
            )
    return out


def short(a, data, methods):
    models = {m: json.loads((a.root / f"{m}.json").read_text()) for m in methods}
    profiles = json.loads((a.root / "profiles.json").read_text())
    width = json.loads((t.prev.ROOT / "width.json").read_text())
    rows = []
    branches = []
    trees = []
    for c, l, obs, values in audit.cases(a, data, "validation"):
        for (idx, n), r in values.items():
            branches.append(dict(client=c, level=l, index=idx, deferred=n, **r))
        choices = picks(obs, values, models, profiles[str(c)], width)
        trees.append((c, l, obs, values, choices))
        for name, (idx, n) in choices.items():
            rows.append(
                dict(
                    client=c,
                    level=l,
                    method=name,
                    index=idx,
                    deferred=n,
                    acted=int(n > 0),
                    later=int(idx > 0),
                    **values[idx, n],
                )
            )
    if "ppo" in models:
        viewer.write(a.root / "actions.html", trees)
    exp.cal.write(a.root / "branches.csv", branches)
    exp.cal.write(a.root / "choices.csv", rows)
    exp.cal.write(a.root / "ceilings.csv", summarize(rows))


def v13_run(a, c, w, ref):
    groups, pools, sig = audit.long_run(a, c, w, "width")
    if sig != ref[2]:
        raise ValueError("width stream drift")
    cfg = live.stream(a, c, w, "width")[2]["phase_gate"]["subset_actor"]
    log = pools["prefill-0"]["phase_gate"]["subset_events"]
    for j, (b, g) in enumerate(zip(ref[0], groups, strict=True)):
        m = t.prev.event(b)
        ev = [e for e in log if e["window"] == j]
        if len(ev) != int(bool(m)):
            raise ValueError("V13 trigger mismatch")
        chosen = t.WAIT
        if m:
            e = ev[0]
            mask = audit.old.actor.select(e["obs"], **cfg)
            if e["candidates"] != [b[i]["request_id"] for i in m] or e["held"] != [
                e["candidates"][i] for i in mask
            ]:
                raise ValueError("V13 action mismatch")
            if mask:
                chosen = t.events(b).index(m), len(mask)
        audit.check_path(g, b, *chosen)
        yield j, g, [e["obs"] for e in ev], chosen, ev


def long(a, methods):
    rows = []
    details = []
    first_only = []
    risk_guard = []
    for c, w in live.additional(a).items():
        if w["split"] != "fresh":
            continue
        ref = audit.long_run(a, c, w, "SA")
        ub = audit.long_run(a, c, w, "UB")
        if ref[2] != ub[2]:
            raise ValueError("different baseline streams")
        for m in ["width", *methods]:
            trials = list(
                v13_run(a, c, w, ref) if m == "width" else audit.paired(a, c, w, m, ref)
            )
            if len(trials) != exp.WINDOWS:
                raise ValueError("missing windows")
            cfg = live.policy(a, c, m) if m != "width" else None
            approved = set()
            for j, g, states, (idx, n), _ in trials:
                p99, tps = None, None
                if n and cfg:
                    # Frozen model, only veto an otherwise selected intervention.
                    p99, tps = actor.predict(states[-1], **cfg)[n, 2:] * 4.0
                    if p99 <= 1 and tps >= -1:
                        approved.add(j)
                b = audit.audit.score([ref[0][j]])
                s = audit.audit.score([g])
                details.append(
                    dict(
                        client=c,
                        method=m,
                        j=j,
                        level=w["levels"][j],
                        steps=len(states),
                        index=idx,
                        deferred=n,
                        pressure=states[-1]["pressure"] if states else None,
                        predicted_p99_pct=p99,
                        predicted_out_tps_pct=tps,
                        safe=bound.allowed(s, b),
                        **bound.effect(s, b),
                    )
                )
            for label, base in [("SA", ref[0]), ("UB", ub[0])]:
                for level in ("high", "low"):
                    periods = [
                        j
                        for j in range(exp.WARM, exp.WINDOWS)
                        if w["levels"][j] == level
                    ]
                    s = audit.audit.score([trials[j][1] for j in periods])
                    b = audit.audit.score([base[j] for j in periods])
                    if m != "width":
                        # Matched replay is valid because cohorts drain and SA
                        # never consults the D length forecast for ordering.
                        early = {j for j in periods if trials[j][3][0] == 0}
                        for enabled, out in (
                            (early, first_only),
                            (approved, risk_guard),
                        ):
                            ablation = audit.audit.score(
                                [
                                    trials[j][1] if j in enabled else ref[0][j]
                                    for j in periods
                                ]
                            )
                            out.append(
                                dict(
                                    client=c,
                                    method=m + "/" + label,
                                    level=level,
                                    acted=len(enabled.intersection(periods)),
                                    later=sum(
                                        j in enabled and trials[j][3][0] > 0
                                        for j in periods
                                    ),
                                    safe=bound.allowed(ablation, b),
                                    **bound.effect(ablation, b),
                                )
                            )
                    rows.append(
                        dict(
                            client=c,
                            method=m + "/" + label,
                            level=level,
                            acted=sum(trials[j][3][0] >= 0 for j in periods),
                            later=sum(trials[j][3][0] > 0 for j in periods),
                            safe=bound.allowed(s, b),
                            **bound.effect(s, b),
                            **s,
                        )
                    )
    exp.cal.write(a.root / "risk_guard.csv", summarize(risk_guard, True))
    exp.cal.write(a.root / "first_only.csv", summarize(first_only, True))
    exp.cal.write(a.root / "events.csv", details)
    exp.cal.write(a.root / "cells.csv", rows)
    exp.cal.write(a.root / "summary.csv", summarize(rows, True))


if __name__ == "__main__":
    a = t.options()
    if a.clients:
        raise ValueError("full grid required")
    data = exp.prepare(a)
    methods = (
        []
        if a.methods == "oracle"
        else ["teacher"]
        if a.methods == "teacher"
        else ["teacher", "ppo"]
    )
    short(a, data, methods)
    if a.methods != "oracle":
        long(a, methods)
