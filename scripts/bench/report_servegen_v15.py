"""Check feedback against request paths and evaluate the frozen V15 actors."""

import json
from statistics import mean

import ceiling_servegen_v15 as ceiling
import numpy as np
import report_servegen_v14 as prior
import servegen_v15 as run
import tail_servegen_v15 as tail
import teacher_servegen_v15 as teacher

from src.serving.schedule.policy import release_actor as actor

exp, old = run.exp, run.old
audit = old.audit
METHODS = ("SA", "UB", "v14", "release", "bounded", "full_pre")


def short(a):
    profiles = json.loads((a.root / "profiles.json").read_text())
    data = json.loads((a.root / "validation.json").read_text())
    methods = (
        "base_pre",
        "base_pg",
        "full_pre",
        "full_pg",
        "release",
        "capacity",
        "bounded",
    )
    models = {k: json.loads((a.root / f"{k}.json").read_text()) for k in methods}
    models["v14"] = json.loads((old.t.ROOT / "teacher.json").read_text())
    for k in ("base_pre", "base_pg", "full_pre", "full_pg"):
        models[k + "_zero"] = dict(models[k], margin=0.0, risk=1.0)
    zero = dict.fromkeys(prior.metrics, 0.0)
    zero["safe"] = True
    rows = []
    for r in data:
        for m, model in models.items():
            picked = zero
            idx = -1
            for i, e in enumerate(r["events"]):
                n, _ = old.actor.decide(e["obs"], profiles[str(r["client"])], model)
                if n:
                    picked = e["labels"][n - 1]["effect"]
                    idx = i
                    break
            rows.append(
                dict(
                    method=m,
                    level=r["level"],
                    client=r["client"],
                    acted=int(idx >= 0),
                    later=int(idx > 0),
                    **{k: picked[k] for k in (*prior.metrics, "safe")},
                )
            )
    exp.cal.write(a.root / "short.csv", prior.summarize(rows, True))


def load(a, c, w, m):
    if w["split"] == "fresh" and m in ("SA", "UB", "v14"):
        v14 = run.previous(a)
        name = "teacher" if m == "v14" else m
        return *old.long_run(v14, c, w, name), old.live.policy(
            v14, c, name
        ) if m == "v14" else None
    ds, rows, spec = run.stream(a, c, w, m)
    groups, pools, sig = audit.read(a.root / m, ds, m, rows, spec)
    if m == "UB":
        for role, p in pools.items():
            audit.check_updates(groups, role, m, p["window_records"])
    return (
        groups,
        pools,
        sig,
        spec.get("phase_gate", {}).get("subset_actor", {}).get("wait"),
    )


def reconstruct(b, members):
    now = b[members[0]]["p_start"] + teacher.EPS
    pending = teacher.snapshot(b, members)
    queued = reserved = blocked = 0
    for p in b:
        if not p["p_end"] <= now < p["finish"]:
            continue
        if p["handoff"] > now:
            blocked = 1
            continue
        transfer = p["handoff"] + p["link_wait"] + p["transfer"]
        if transfer > now:
            reserved += 1
        elif transfer + p["d_wait"] > now:
            queued += 1
    return dict(
        **pending,
        pressure=[len(pending["ages"]) / 4, queued / 4, reserved / 4, blocked],
    )


def check(state, b, members):
    expected = reconstruct(b, members)
    if state["pressure"] != expected["pressure"]:
        raise ValueError(("pressure mismatch", state, expected))
    if "ages" in state and (
        state["backlog"] != expected["backlog"]
        or len(state["ages"]) != len(expected["ages"])
        or not np.allclose(state["ages"], expected["ages"], rtol=0, atol=1.1e-8)
    ):
        raise ValueError(("feedback mismatch", state, expected))


def forecast(profile, b, members):
    # Score current D services only, over the predicted horizon of the
    # unmodified P batch. Future finishes enter only the evaluation target.
    state = reconstruct(b, members)
    now = b[members[0]]["p_start"]
    horizon = sum(b[i]["x"] for i in members) / 30000.0 + 0.002
    live = [
        p
        for p in b
        if p["handoff"] + p["link_wait"] + p["transfer"] + p["d_wait"]
        <= now + teacher.EPS
        < p["finish"]
    ]
    if len(live) != len(state["ages"]):
        raise ValueError("live service mismatch")
    count = sum(p["finish"] <= now + horizon for p in live)
    demand = (
        len(members)
        + round(4 * sum(state["pressure"][1:3]))
        + int(state["pressure"][3])
    )
    d = profile["decode"]
    mix = actor.Gauss8Mixture(d["means"], d["variances"], d["weights"])
    free, _, overflow = actor.turnover(mix, state["ages"], horizon, demand)
    expected = free - (4 - len(live))
    shortage = int(demand > 4 - len(live) + count)
    return {
        "live": len(live),
        "actual": count,
        "predicted": expected,
        "error": abs(count - expected),
        "overflow": shortage,
        "probability": overflow,
        "brier": (shortage - overflow) ** 2,
        "static_brier": int(shortage != int(demand > 4 - len(live))),
    }


def process(a, c, w, methods):
    cohort = "holdout" if w["split"] == "holdout" else "development"
    ref, _, sig, _ = load(a, c, w, "SA")
    ub, pools, signature, _ = load(a, c, w, "UB")
    if sig != signature:
        raise ValueError("UB stream mismatch")
    gamma = audit.gamma_rows(c, "UB", pools)
    rows, details, estimates = [], [], []
    bank = {}
    tails = []
    for m in methods:
        if m == "UB":
            continue
        actions = {}
        if m == "SA":
            groups = ref
            actions = dict.fromkeys(range(len(groups)), old.t.WAIT)
        else:
            groups, pools, signature, cfg = load(a, c, w, m)
            if sig != signature:
                raise ValueError("stream mismatch")
            log = pools["prefill-0"]["phase_gate"]["subset_events"]
            for j, (b, g) in enumerate(zip(ref, groups, strict=True)):
                states, action = old.verify_native(b, g, log, j, policy=cfg)
                actions[j] = action
                idx, n = action
                events = old.t.events(b)
                for state, members in zip(states, events):
                    check(state, b, members)
                if j < exp.WARM:
                    continue
                if m == "v14":
                    for k, members in enumerate(events):
                        estimates.append(
                            dict(
                                cohort=cohort,
                                client=c,
                                j=j,
                                index=k,
                                **forecast(cfg["profile"], b, members),
                            )
                        )
                s, base = audit.score([g]), audit.score([b])
                cost = (
                    teacher.targets(g, b, events[idx], n)
                    if n
                    else dict.fromkeys(
                        (
                            "admitted",
                            "deferred",
                            "following",
                            "prior",
                            "tail",
                            "busy",
                            "scale",
                        ),
                        0.0,
                    )
                )
                details.append(
                    dict(
                        cohort=cohort,
                        client=c,
                        level=w["levels"][j],
                        j=j,
                        method=m,
                        index=idx,
                        steps=len(states),
                        held=n,
                        safe=old.bound.allowed(s, base),
                        **cost,
                        **old.bound.effect(s, base),
                    )
                )
        bank[m] = (groups, actions)

    def record(m, groups, actions, selected):
        for label, baseline in (("UB", ub), ("SA", ref)):
            if label == m:
                continue
            for level in ("high", "low"):
                ids = [
                    j for j in range(exp.WARM, exp.WINDOWS) if w["levels"][j] == level
                ]
                s = audit.score([groups[j] for j in ids])
                base = audit.score([baseline[j] for j in ids])
                if label == "SA" and m in METHODS:
                    tails.append(
                        dict(
                            cohort=cohort,
                            client=c,
                            method=m,
                            level=level,
                            **tail.pooled(groups, ref, actions, ids),
                        )
                    )
                rows.append(
                    dict(
                        cohort=cohort,
                        client=c,
                        method=m + "/" + label,
                        level=level,
                        policies=" ".join(selected[j] for j in ids),
                        acted=sum(actions[j][1] > 0 for j in ids),
                        later=sum(actions[j][0] > 0 for j in ids),
                        safe=old.bound.allowed(s, base),
                        **old.bound.effect(s, base),
                        **s,
                    )
                )

    for m, (groups, actions) in bank.items():
        record(m, groups, actions, dict.fromkeys(actions, m))
    if set(methods) == set(METHODS):
        routes = [
            item
            for item in json.loads((a.root / "routes.json").read_text())
            if item["client"] == c
        ]
        if {item["kind"] for item in routes} != {"g8_xy", "gamma"}:
            raise ValueError("missing routes")
        for result in ceiling.replay(bank, w["levels"], routes, ub):
            record(*result)
    return rows, details, estimates, gamma, tails


def main(a):
    if a.clients:
        raise ValueError("full grid required")
    short(a)
    gamma = []
    tails = []
    rows, details, estimates = [], [], []
    for c, w in run.data(a).items():
        if w["split"] == "online":
            continue
        cells, events, probes, updates, costs = process(a, c, w, METHODS)
        gamma.extend(updates)
        tails.extend(costs)
        rows.extend(cells)
        details.extend(events)
        estimates.extend(probes)
    summary = []
    for cohort in ("development", "holdout"):
        sub = [r for r in rows if r["cohort"] == cohort]
        summary.extend(dict(cohort=cohort, **r) for r in prior.summarize(sub, True))
        live = [r for r in estimates if r["cohort"] == cohort and r["live"]]
        print(
            cohort,
            len(live),
            {
                k: mean(r[k] for r in live)
                for k in ("predicted", "actual", "error", "brier", "static_brier")
            },
        )
    for name, records in (
        ("cells", rows),
        ("events", details),
        ("forecast", estimates),
        ("summary", summary),
        ("gamma", gamma),
        ("tails", tails),
    ):
        exp.cal.write(a.root / f"{name}.csv", records)


if __name__ == "__main__":
    main(run.options())
