"""Evaluate V16 against dynamic UniBoost on matched native paths."""

import json
from statistics import mean

import gate_servegen_v16 as binary
import numpy as np
import report_servegen_v15 as prev
import servegen_v16 as run

from src.serving.schedule.policy import delay_actor as actor

old, exp, audit = run.old, run.exp, run.old.audit


def read(a, c, w, m):
    ds, trace, spec = run.stream(a, c, w, m)
    groups, pools, sig = audit.read(a.root / m, ds, m, trace, spec)
    if m == "UB":
        for role, p in pools.items():
            audit.check_updates(groups, role, m, p["window_records"])
    return (
        groups,
        pools,
        sig,
        spec.get("phase_gate", {}).get("subset_actor", {}).get("wait"),
    )


def select_offer(offers, model, strict):
    # Each expert can offer at most once. A rejected proposal retires that
    # expert. Passing now preserves only experts that would themselves wait.
    for k, choices in offers:
        x = choices[0][2]
        values = actor.scores(x, model)
        for name, n, y in choices:
            if not np.allclose(x, y, rtol=0, atol=1e-7):
                raise ValueError("different state at common proposal")
        eligible = [
            (name, n)
            for name, n, _ in choices
            if values[n] > 0 and (not strict or max(x[n, 1], x[n, 2]) <= 1e-8)
        ]
        if eligible:
            return max(eligible, key=lambda pair: values[pair[1]])[0]
    return "SA"


def measures(b, g, members, n, x):
    cost = prev.teacher.targets(g, b, members, n)
    held = set(sorted(members, key=lambda i: (b[i]["x"], i))[-n:])
    now = b[members[0]]["p_start"]
    wait = [1000 * (p["p_wait"] - r["p_wait"]) for p, r in zip(g, b, strict=True)]
    effect = old.effects({old.t.WAIT: b, (0, n): g})[0, n]
    return dict(
        start=min(wait[i] for i in held),
        start_pred=x[n, 11],
        held=sum(wait[i] for i in held) / len(b),
        held_pred=x[n, 3],
        following=sum(v for v, r in zip(wait, b, strict=True) if r["p_start"] > now)
        / len(b),
        following_pred=x[n, 4],
        mean_change=sum(
            cost[k] for k in ("admitted", "deferred", "following", "prior")
        ),
        mean_pred=x[n, 0],
        tail=cost["tail"],
        tail_proxy=x[n, 1],
        busy=cost["busy"],
        busy_proxy=x[n, 2],
        **effect,
    )


def process(a, c, w, legacy=False):
    cohort = "regression" if legacy else "new"
    methods = ("SA", "UB", "v14", "release") if legacy else run.METHODS
    delay = json.loads((a.root / "delay.json").read_text())

    def load(m):
        if legacy:
            args = type(a)(**dict(vars(a), root=run.v15.ROOT))
            return prev.load(args, c, w, m)
        return read(a, c, w, m)

    sa, _, sig, _ = load("SA")
    ub, pools, check, _ = load("UB")
    if sig != check:
        raise ValueError("different UB stream")
    gamma = audit.gamma_rows(c, "UB", pools)
    steps, events, rows, tails = [], [], [], []
    ids = range(exp.WARM, exp.WINDOWS)
    bank = {"SA": (sa, dict.fromkeys(ids, old.t.WAIT))}
    proposals = {j: {} for j in ids}
    for m in methods[2:]:
        groups, pools, check, cfg = load(m)
        if sig != check:
            raise ValueError("different actor stream")
        log = pools["prefill-0"]["phase_gate"]["subset_events"]
        actions = {}
        for j, (b, g) in enumerate(zip(sa, groups, strict=True)):
            states, action = old.verify_native(b, g, log, j, policy=cfg)
            actions[j] = action
            k, n = action
            members = old.t.events(b)
            for state, block in zip(states, members):
                prev.check(state, b, block)
            if j < exp.WARM:
                continue
            steps.append(
                {
                    "cohort": cohort,
                    "client": c,
                    "j": j,
                    "method": m,
                    "visited": len(states),
                    "index": k,
                    "count": n,
                }
            )
            if not n:
                continue
            obs = states[k]
            if m == "v14":
                obs = {**obs, **prev.teacher.snapshot(b, members[k])}
            x = actor.features(obs, cfg["profile"], delay["coef"])
            if m in ("v14", "release"):
                proposals[j].setdefault(k, []).append((m, n, x))
            events.append(
                dict(
                    cohort=cohort,
                    client=c,
                    level=w["levels"][j],
                    j=j,
                    method=m,
                    k=k,
                    n=n,
                    **measures(b, g, members[k], n, x),
                )
            )
        bank[m] = (groups, actions)

    def record(name, selected):
        pool = {**bank, "UB": (ub, dict.fromkeys(ids, old.t.WAIT))}
        groups = {j: pool[m][0][j] for j, m in selected.items()}
        actions = {j: pool[m][1][j] for j, m in selected.items()}
        for level in ("high", "low"):
            periods = [i for i in ids if w["levels"][i] == level]
            s = audit.score([groups[i] for i in periods])
            if name != "SA" and "oracle" not in name:
                tails.append(
                    dict(
                        cohort=cohort,
                        client=c,
                        level=level,
                        method=name,
                        **prev.tail.pooled(groups, sa, actions, periods),
                    )
                )
            for label, base in (("UB", ub), ("SA", sa)):
                if label == name or "oracle" in name and label == "SA":
                    continue
                ref = audit.score([base[i] for i in periods])
                rows.append(
                    dict(
                        cohort=cohort,
                        client=c,
                        level=level,
                        method=name + "/" + label,
                        source=" ".join(selected[i] for i in periods),
                        acted=sum(actions[i][1] > 0 for i in periods),
                        later=sum(actions[i][0] > 0 for i in periods),
                        safe=old.bound.allowed(s, ref),
                        **old.bound.effect(s, ref),
                        **s,
                    )
                )

    for m in bank:
        record(m, dict.fromkeys(ids, m))
    for strict, name in [(False, "offers"), (True, "guard")]:
        selected = {
            j: select_offer(sorted(proposals[j].items()), delay, strict) for j in ids
        }
        record(name, selected)
    for name in ("gate_pre", "gate_pg"):
        gate = json.loads((a.root / f"{name}.json").read_text())
        record(
            name, {j: binary.decide(sorted(proposals[j].items()), gate) for j in ids}
        )
    if not legacy:
        # Compare a single choice to period-by-period selection, using only
        # native paths. No mixing UB with a different policy within a cell.
        fixed, flex = {}, {}
        for level in ("high", "low"):
            periods = [i for i in ids if w["levels"][i] == level]
            _, _, single, mixed = prev.ceiling.ceiling(bank, periods, ub)
            fixed.update(zip(periods, single, strict=True))
            flex.update(zip(periods, mixed, strict=True))
        record("fixed_oracle", fixed)
        record("period_oracle", flex)
    return rows, events, tails, gamma, steps


def short(a):
    profiles = json.loads((run.v15.ROOT / "profiles.json").read_text())
    tests = json.loads((run.v15.ROOT / "validation.json").read_text())
    models = {
        m: json.loads((a.root / f"{m}.json").read_text())
        for m in ("actor", "delay", "pg", "release")
    }
    models["v14"] = json.loads((old.t.ROOT / "teacher.json").read_text())
    models["no_price"] = dict(models["delay"], wait=0.0)
    models["linear_time"] = dict(models["delay"], coef=[2.0, 1 / 30, 0.0, 0.0])
    rows = []
    for m, model in models.items():
        for t in tests:
            result = dict.fromkeys(prev.prior.metrics, 0.0)
            result["safe"] = True
            idx = -1
            for k, e in enumerate(t["events"]):
                n, _ = old.actor.decide(e["obs"], profiles[str(t["client"])], model)
                if n:
                    idx = k
                    result = e["labels"][n - 1]["effect"]
                    break
            rows.append(
                dict(
                    method=m,
                    client=t["client"],
                    level=t["level"],
                    acted=int(idx >= 0),
                    later=int(idx > 0),
                    **result,
                )
            )
    exp.cal.write(a.root / "short.csv", prev.prior.summarize(rows, True))


def evaluate(a, legacy):
    if a.clients:
        raise ValueError("full client set required")
    if legacy:
        data = run.v15.data(type(a)(**dict(vars(a), root=run.v15.ROOT)))
    else:
        data = run.data(a)
        short(a)
    tables = {k: [] for k in ("cells", "events", "tails", "gamma", "steps")}
    for c, w in data.items():
        if w["split"] == "online":
            continue
        for target, rows in zip(tables.values(), process(a, c, w, legacy), strict=True):
            target.extend(rows)
        print("audited", c, flush=True)
    tables["summary"] = prev.prior.summarize(tables["cells"], True)
    for m in dict.fromkeys(r["method"] for r in tables["events"]):
        samples = [r for r in tables["events"] if r["method"] == m]
        print(
            m,
            len(samples),
            {
                k: mean(abs(r[k] - r[k + "_pred"]) for r in samples)
                for k in ("start", "held", "following")
            },
        )
    for label, rows in tables.items():
        exp.cal.write(a.root / (("old_" if legacy else "") + label + ".csv"), rows)


if __name__ == "__main__":
    args = run.teacher.options()
    evaluate(args, args.methods == "regression")
