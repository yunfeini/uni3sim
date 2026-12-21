"""Reconstruct counterfactual stopping trees, checking all native prefixes."""

import json
from types import SimpleNamespace

import live_servegen_v14 as live
import train_servegen_v13 as old

from src.serving.schedule.policy import wait_actor as actor

t = live.trial
exp, audit, prev = t.exp, t.audit, t.prev
bound = old.bound
EPS = prev.EPS


def profiles(a, data):
    extra = live.additional(a)
    if set(data) & set(extra):
        raise ValueError("overlapping customers")
    p = {c: old.profile(g) for c, g in old.gauss.profiles(a, {**data, **extra}).items()}
    exp.cal.pin(a.root / "profiles.json", p)
    return p


def check_path(g, b, idx, count):
    if not count:
        old.verify(b, g, (), ())
        return
    m = t.events(b)[idx]
    if not 0 < count < len(m):
        raise ValueError("invalid width")
    held = set(sorted(m, key=lambda i: (b[i]["x"], i))[-count:])
    start = b[m[0]]["p_start"] - b[0]["arrival"]
    for i, (p, r) in enumerate(zip(g, b, strict=True)):
        if (p["x"], p["y"]) != (r["x"], r["y"]):
            raise ValueError("different requests")
        for key in ("arrival", "p_start", "p_end", "handoff", "finish"):
            x = p[key] - g[0]["arrival"]
            y = r[key] - b[0]["arrival"]
            if (min(x, y) < start - EPS or key == "arrival") and abs(x - y) > EPS:
                raise ValueError("different prefix")
        x = p["p_start"] - g[0]["arrival"]
        if i in m and (x <= start + EPS if i in held else abs(x - start) > EPS):
            raise ValueError(("wrong mask", i, idx, count))


def verify_native(control, group, log, j, policy=None, expected=None):
    ev = [e for e in log if e["window"] == j]
    members = t.events(control)
    actual = t.WAIT
    if policy is not None and expected is not None:
        raise ValueError("mixed probe and policy")
    obs = []
    for k, m in enumerate(members):
        if k >= len(ev):
            raise ValueError("skipped opportunity")
        e = ev[k]
        state = e["obs"]
        clock = control[m[0]]["p_start"] - control[0]["arrival"]
        if (
            e["index"] != k
            or state["index"] != k
            or e["candidates"] != [group[i]["request_id"] for i in m]
            or state["prompt"] != [control[i]["x"] for i in m]
            or abs(e["t"] - group[0]["arrival"] - clock) > EPS
            or abs(state["elapsed"] - clock) > EPS
            or state["previous"] != (obs[-1]["pressure"] if obs else [0.0] * 4)
            or any(
                abs(control[i]["p_wait"] - dt) > EPS
                for i, dt in zip(m, state["wait"], strict=True)
            )
        ):
            raise ValueError(("invalid state", j, k))
        obs.append(state)
        if policy is not None:
            action, lp = actor.decide(state, window=j, **policy)
            if (
                action != e["action"]
                or (lp is None) != (e["logp"] is None)
                or lp is not None
                and abs(e["logp"] - lp) > 1e-8
            ):
                raise ValueError("actor replay mismatch")
        if e["action"]:
            actual = k, e["action"]
            ids = [e["candidates"][i] for i in actor.caps(state)[e["action"] - 1]]
            if e["held"] != ids:
                raise ValueError("wrong candidates")
            break
        if e["held"]:
            raise ValueError("WAIT held requests")
    if len(ev) != len(obs) or (expected is not None and actual != expected):
        raise ValueError(("wrong stopping event", j, actual, expected))
    check_path(group, control, *actual)
    return obs, actual


def read_case(a, c, l, g, m):
    ds, trace, spec = t.probe(a, c, l, g)
    groups, pools, _ = audit.read(a.root, ds, "A", trace, spec)
    log = pools["prefill-0"]["phase_gate"]["subset_events"]
    arms = {}
    for j, (plan, branch) in enumerate(zip(t.plans(g), groups, strict=True)):
        obs, _ = verify_native(g, branch, log, j, expected=plan)
        if j == 0:
            states = obs
        if obs != states[: len(obs)]:
            raise ValueError("different feedback before intervention")
        arms[plan] = branch
    if m:
        # V13 already enumerated the first wide event. Reuse only its width actions.
        ds, trace, spec = prev.probe(a, c, l, g, m)
        original, _, _ = audit.read(prev.ROOT, ds, "A", trace, spec)
        check_path(original[0], g, *t.WAIT)
        k = t.events(g).index(m)
        prior = old.observations(
            SimpleNamespace(root=prev.ROOT, source=a.source),
            c,
            json.loads((prev.ROOT / "paired_streams.json").read_text())[str(c)],
        )[l][1]
        if not all(states[k][f] == prior[f] for f in ("pressure", "prompt", "wait")):
            raise ValueError("V13 state mismatch")
        for n, local in enumerate(actor.caps(states[k]), 1):
            held = tuple(m[i] for i in local)
            branch = original[1 + prev.actions(m).index(held)]
            check_path(branch, g, k, n)
            arms[k, n] = branch
    if len(arms) != 1 + sum(len(s["prompt"]) - 1 for s in states):
        raise ValueError("incomplete action tree")
    return states, arms


def effects(arms):
    base = audit.score([arms[t.WAIT]])
    out = {}
    for key, branch in arms.items():
        score = audit.score([branch])
        out[key] = dict(**bound.effect(score, base), safe=bound.allowed(score, base))
    return out


def utility(r):
    # Keep V12 reward as the reported metric. Explicit additional training costs.
    return (
        r["gain"]
        - 0.02 * int(not r["safe"])
        - 0.002 * (max(r["p99_pct"] - 1, 0) + max(-1 - r["out_tps_pct"], 0))
    )


def cases(a, data, split):
    for case in prev.cases(a, {c: w for c, w in data.items() if w["split"] == split}):
        obs, arms = read_case(a, *case)
        yield case[0], case[1], obs, effects(arms)


def long_run(a, c, w, method):
    ds, rows, spec = live.stream(a, c, w, method)
    groups, pools, sig = audit.read(a.root / method, ds, method, rows, spec)
    if method == "UB":
        for role, p in pools.items():
            audit.check_updates(groups, role, method, p["window_records"])
    return groups, pools, sig


def paired(a, c, w, method, ref):
    groups, pools, sig = long_run(a, c, w, method)
    if sig != ref[2]:
        raise ValueError("different long streams")
    cfg = live.policy(a, c, method)
    log = pools["prefill-0"]["phase_gate"]["subset_events"]
    for j, (g, b) in enumerate(zip(groups, ref[0], strict=True)):
        obs, action = verify_native(b, g, log, j, policy=cfg)
        yield j, g, obs, action, [e for e in log if e["window"] == j]
