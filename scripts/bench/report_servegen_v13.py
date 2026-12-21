"""Same-event action frontiers and an independent native policy replay."""

import json
from statistics import mean

import train_servegen_v13 as train
import view_servegen_v13 as viewer

actor, trial, exp, audit, bound = (
    train.actor,
    train.trial,
    train.exp,
    train.audit,
    train.bound,
)
metrics = ("gain", *(m + "_pct" for m in audit.METRICS))


def choices(r, models):
    o = r["outcomes"]
    obs = r["obs"]
    prefixes = actor.caps(obs) if obs else []

    def best(predicate):
        return max(
            (k for k in o if not k or predicate(k)),
            key=lambda k: round(o[k]["gain"], 10),
        )

    picks = {
        "single": best(lambda k: len(k) == 1),
        "pair": best(lambda k: len(k) <= 2),
        "cap": best(lambda k: k in prefixes),
        "any": best(lambda k: True),
        "safe_single": best(lambda k: len(k) == 1 and o[k]["safe"]),
        "safe": best(lambda k: o[k]["safe"]),
        "longest": prefixes[0] if prefixes else (),
    }
    for name, model in models.items():
        picks[name] = actor.select(obs, r["profile"], model) if obs else ()
    if obs:
        for name, changes in [
            ("width_only", {"variant": "width"}),
            ("guard_only", {"guard": True}),
        ]:
            picks[name] = actor.select(
                obs, r["profile"], dict(models["full"], **changes)
            )
    else:
        picks.update(width_only=(), guard_only=())
    return picks


def summary(rows):
    out = []
    for method in dict.fromkeys(r["method"] for r in rows):
        sub = [r for r in rows if r["method"] == method]
        out.append(
            dict(
                method=method,
                cells=len(sub),
                acted=sum(r["acted"] for r in sub),
                wins=sum(r["gain"] > 1e-8 for r in sub),
                breaches=sum(not r["safe"] for r in sub),
                **{k: mean(r[k] for r in sub) for k in metrics},
            )
        )
    return out


def timing(a, data, records):
    """Compare two extensions of the same single-request intervention."""
    rows = []
    for r in records:
        c, l, m = r["client"], r["level"], r["members"]
        ds = f"sg_probe_{c}_{l}"
        groups, _, _ = audit.read(
            exp.ROOT / "probes", ds, "A", *bound.trial.probe(a, data[c], l, "A")
        )
        bound.evaluate(groups)
        base = audit.score([groups[0]])
        scores = {}
        for (kind, i), g in zip(bound.trial.ACTIONS, groups, strict=True):
            if kind != "P":
                continue
            s = audit.score([g])
            scores[i] = dict(**s, **bound.effect(s, base), safe=bound.allowed(s, base))
        outcomes = r["outcomes"]
        # Compare individual timestamps in seconds, before dividing by busy time.
        control, _ = train.observations(a, c, data[c])[l]
        ds2, rows2, spec2 = trial.probe(a, c, l, control, m)
        arms, _, _ = audit.read(a.root, ds2, "A", rows2, spec2)
        train.verify(groups[0], arms[0], m, ())
        for j, i in enumerate(m):
            train.verify(
                groups[bound.trial.ACTIONS.index(("P", i))], arms[j + 1], m, ()
            )
        single = [v for k, v in outcomes.items() if len(k) <= 1]
        any_time = [outcomes[()], *scores.values()]
        for name, options in (
            ("single", single),
            ("any_time", any_time),
            ("any_subset", outcomes.values()),
            ("union", [*any_time, *outcomes.values()]),
        ):
            for safe in (False, True):
                pick = max(
                    (v for v in options if not safe or v["safe"]),
                    key=lambda v: round(v["gain"], 10),
                )
                rows.append(
                    dict(
                        client=c,
                        level=l,
                        method=("safe_" if safe else "") + name,
                        acted=int(pick["gain"] > trial.EPS),
                        safe=pick["safe"],
                        **{k: pick[k] for k in metrics},
                    )
                )
    exp.cal.write(a.root / "timing.csv", rows)
    exp.cal.write(a.root / "timing_summary.csv", summary(rows))


def report(a, data, profiles, models):
    for split in ("teacher", "validation"):
        rows = []
        branches = []
        regrets = []
        records = train.dataset(a, data, profiles, split)
        for r in records:
            meta = {
                "client": r["client"],
                "level": r["level"],
                "width": len(r["members"]),
            }
            for subset, s in r["outcomes"].items():
                branches.append(dict(**meta, held=subset, **s))
            outcomes = r["outcomes"]
            peak = max(v["gain"] for v in outcomes.values())
            for method, subset in choices(r, models).items():
                same = max(
                    v["gain"] for k, v in outcomes.items() if len(k) == len(subset)
                )
                regrets.append(
                    dict(
                        **meta,
                        method=method,
                        deferred=len(subset),
                        width_regret=peak - same,
                        member_regret=same - outcomes[subset]["gain"],
                    )
                )
                rows.append(
                    dict(
                        **meta,
                        method=method,
                        held=subset,
                        acted=int(bool(subset)),
                        **r["outcomes"][subset],
                    )
                )
        exp.cal.write(a.root / f"{split}_branches.csv", branches)
        exp.cal.write(a.root / f"{split}_regret.csv", regrets)
        exp.cal.write(a.root / f"{split}_choices.csv", rows)
        exp.cal.write(a.root / f"{split}_summary.csv", summary(rows))
        if split == "validation":
            timing(a, data, records)
            viewer.write(records, models, actor, a.root / "actions.html")
            print(split)
            for row in summary(rows):
                print(*(round(v, 5) if type(v) == float else v for v in row.values()))


def run_live(a, data, policies):
    rows = []
    events = []
    mode = a.methods
    for c, w in data.items():
        if w["split"] != "validation":
            continue
        deploy = dict(policies[str(c)])
        if mode == "width":
            deploy["model"] = json.loads((a.root / "width.json").read_text())
        ds, trace, spec = train.live.stream(a, c, w, deploy)
        groups, pools, signature = audit.read(a.root / mode, ds, "A", trace, spec)
        ref = {}
        for method in ("SA", "UB", "SS"):
            base, p, original = audit.read(
                exp.ROOT, f"sg_v12_{c}", method, w["rows"], exp.config(a, method)
            )
            if original != signature:
                raise ValueError("different native streams")
            if method == "UB":
                for role, pool in p.items():
                    audit.check_updates(base, role, method, pool["window_records"])
            ref[method] = base
        native = pools["prefill-0"]["phase_gate"]["subset_events"]
        short = train.observations(a, c, w)
        for j, base in enumerate(ref["SA"]):
            members = trial.event(base)
            current = [e for e in native if e["window"] == j]
            if len(current) != int(bool(members)):
                raise ValueError(("inconsistent native opportunities", c, j))
            chosen = ()
            if current:
                e = current[0]
                ids = [base[i]["request_id"] for i in members]
                mask = actor.select(e["obs"], **deploy)
                chosen = tuple(members[i] for i in mask)
                if (
                    e["candidates"] != ids
                    or e["held"] != [ids[i] for i in mask]
                    or abs(e["t"] - base[members[0]]["p_start"]) > trial.EPS
                ):
                    raise ValueError(("decision mismatch", c, j))
            train.verify(base, groups[j], members, chosen)
            matched = w["levels"].index(w["levels"][j], exp.WARM) == j
            if matched:
                obs = short[w["levels"][j]][1]
                if obs != (current[0]["obs"] if current else None):
                    raise ValueError(("short vs long state mismatch", c, j))
                ds2, rows2, spec2 = trial.probe(a, c, w["levels"][j], base, members)
                arms, _, _ = audit.read(a.root, ds2, "A", rows2, spec2)
                selected = arms[[(), *trial.actions(members)].index(chosen)]
                train.verify(selected, groups[j], members, ())
            now, baseline = audit.score([groups[j]]), audit.score([base])
            pressure = current[0]["obs"]["pressure"] if current else None
            if pressure is None:
                state = "no_event"
            elif pressure[1] or pressure[3]:
                state = "queued_or_blocked"
            elif pressure[0]:
                state = "running_unqueued"
            else:
                state = "not_running"
            events.append(
                dict(
                    client=c,
                    j=j,
                    level=w["levels"][j],
                    matched=int(matched),
                    width=len(members),
                    held=chosen,
                    pressure=pressure,
                    state=state,
                    safe=bound.allowed(now, baseline),
                    acted=int(bool(chosen)),
                    **bound.effect(now, baseline),
                )
            )
        for level in ("high", "low"):
            periods = [
                j for j in range(exp.WARM, exp.WINDOWS) if w["levels"][j] == level
            ]
            for label, series in ref.items():
                for method, selected_periods in (
                    (label, periods),
                    (label + "_extra", periods[1:]),
                ):
                    b = audit.score([series[j] for j in selected_periods])
                    s = audit.score([groups[j] for j in selected_periods])
                    rows.append(
                        dict(
                            client=c,
                            level=level,
                            method=method,
                            acted=sum(
                                e["acted"]
                                for e in events
                                if e["client"] == c and e["j"] in selected_periods
                            ),
                            safe=bound.allowed(s, b),
                            **bound.effect(s, b),
                            **s,
                        )
                    )
    per_state = [dict(e, method=e["state"]) for e in events if e["j"] >= exp.WARM]
    exp.cal.write(a.root / f"{mode}_states.csv", summary(per_state))
    exp.cal.write(a.root / f"{mode}_events.csv", events)
    exp.cal.write(a.root / f"{mode}_cells.csv", rows)
    exp.cal.write(a.root / f"{mode}_summary.csv", summary(rows))
    for r in summary(rows):
        print(r)


if __name__ == "__main__":
    a = trial.options()
    data, profiles = train.prepare(a)
    frozen = json.loads((a.root / "frozen.json").read_text())
    if frozen["teacher_sha"] != exp.sg.sha(a.root / "teacher_map.json"):
        raise ValueError("teacher map changed")
    frozen["models"]["width"] = json.loads((a.root / "width.json").read_text())
    report(a, data, profiles, frozen["models"])
    if a.methods in ("live", "width"):
        run_live(a, data, frozen["policies"])
