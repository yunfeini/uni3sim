"""Reconstruct first-offer branches. Verify identical native prefixes and feedback."""

import argparse

import servegen_v19 as run

from src.serving.schedule.policy import joint_event as joint

exp, prev = run.exp, run.prev
audit, old = prev.audit, prev.old
ROOT = run.ROOT
BASE = {"UB": "UB", "A": "SA", "PA": "pg"}


def read(a, c, w, m):
    if m in BASE and a.split != "new":
        opts = argparse.Namespace(
            root=run.study.ROOT / a.split, source=a.source, split=a.split
        )
        return prev.read(opts, c, w, BASE[m])
    key = BASE.get(m, m)
    ds, rows, spec = run.stream(a, c, w, key)
    return (
        *audit.read(a.root / key, ds, key, rows, spec),
        spec.get("phase_gate") if m != "A" else None,
    )


def control(a, c, w):
    bank = {m: read(a, c, w, m) for m in BASE}
    if len({v[2] for v in bank.values()}) != 1:
        raise ValueError("control stream mismatch")
    prev.verify(c, {"SA": bank["A"], "UB": bank["UB"]})
    groups, pools, _, cfg = bank["PA"]
    if a.split == "new":
        cfg = cfg["subset_actor"]["wait"]
    prev.last.actions(groups, pools, cfg, bank["A"][0], "pg")
    return bank


def compare_events(expected, actual, arm):
    if len(expected) != len(actual):
        raise ValueError("proposal count changed")
    for base, live in zip(expected, actual, strict=True):
        for k in ("window", "t", "index", "candidates", "obs"):
            if base[k] != live[k]:
                raise ValueError(("different pre-action state", k, base[k], live[k]))
        offered = base["action"]
        if (
            live["proposal"] != offered
            or live["arm"] != (arm if offered else None)
            or live["action"] != (offered if arm.startswith("P") else 0)
            or live["held"] != (base["held"] if arm.startswith("P") else [])
        ):
            raise ValueError("incorrect P intervention")
    return expected[-1] if expected and expected[-1]["action"] else None


def verify_decode(events, offer, arm):
    applied = guarded = eligible = 0
    for e in events:
        # At equal times decode plans first (lexical pool order).
        mode = arm[-1] if offer and e["t"] > offer["t"] else "A"
        if e["order_mode"] != mode or e["action"] != int(mode != "A"):
            raise ValueError(("wrong signal time", e["t"], mode, e["order_mode"]))
        if mode == "R":
            if not 0 <= e["confidence"] <= 1 + 1e-10:
                raise ValueError("invalid confidence")
            guarded += int(e["confidence"] < 0.6)
        if mode != "A":
            eligible += 1
            applied += int(mode != "R" or e["confidence"] >= 0.6)
    return eligible, applied, guarded


def replay(bank, m, router=None):
    groups, pools, sig, cfg = bank[m]
    pg = bank["PA"][1]["prefill-0"]["phase_gate"]["subset_events"]
    logs = pools["prefill-0"]["phase_gate"]["subset_events"]
    d = pools["decode-0"]["phase_gate"]
    if sig != bank["UB"][2] or len(logs) != len(pg):
        raise ValueError("invalid paired paths")
    result = []
    for j, g in enumerate(groups):
        expected = [e for e in pg if e["window"] == j]
        offer = expected[-1] if expected and expected[-1]["action"] else None
        arm = m
        if router is not None:
            arm = (
                joint.select(
                    offer["obs"],
                    cfg["subset_actor"]["wait"]["profile"],
                    offer["action"],
                    router,
                )
                if offer
                else "A"
            )
        compare_events(expected, [e for e in logs if e["window"] == j], arm)
        ref = bank["A"][0][j]
        plan = (
            (offer["index"], offer["action"])
            if offer and arm.startswith("P")
            else old.t.WAIT
        )
        if offer:
            cutoff = offer["t"]
            for p, b in zip(g, ref, strict=True):
                for k in ("arrival", "p_start", "p_end", "handoff", "finish"):
                    if min(p[k], b[k]) < cutoff - 1e-8 and abs(p[k] - b[k]) > 1e-8:
                        raise ValueError("trajectory diverged before proposal")
            if plan != old.t.WAIT:
                old.check_path(g, ref, *plan)
        events = [e for e in d["trajectory"] if int(e["t"] // exp.PERIOD) == j]
        eligible, applied, guarded = verify_decode(events, offer, arm)
        if not applied:
            old.old.verify(bank["PA" if arm.startswith("P") else "A"][0][j], g, (), ())
        result.append(
            {
                "window": j,
                "choice": arm if offer else "A",
                "offered": int(bool(offer)),
                "eligible": eligible,
                "applied": applied,
                "guarded": guarded,
            }
        )
    if (
        sum(r["applied"] for r in result) != d["reorders"]
        or sum(r["guarded"] for r in result) != d["guarded"]
    ):
        raise ValueError("D action counts differ")
    return result


def score(bank, ids, arms):
    return audit.score([bank[m][0][i] for i, m in zip(ids, arms, strict=True)])


def blocks(w, teacher=False):
    for level in prev.last.LOADS:
        ids = [i for i, l in enumerate(w["levels"]) if l == level]
        # Keep the groups in two actual 12-burst periods. The first
        # post-warm pair was previously used for V16 training.
        if teacher:
            yield level, ids[:6]
            yield level, ids[7:]
        else:
            yield level, ids[6:]


def effect(s, b):
    return dict(**old.bound.effect(s, b), safe=old.bound.allowed(s, b))


def teacher(a, c, w, bank):
    records = []
    logs = bank["PA"][1]["prefill-0"]["phase_gate"]["subset_events"]
    for level, ids in blocks(w, True):
        base = score(bank, ids, ["A"] * len(ids))
        ub = score(bank, ids, ["UB"] * len(ids))
        items = []
        for j in ids:
            event = next((e for e in logs if e["window"] == j and e["action"]), None)
            local = {m: audit.score([bank[m][0][j]]) for m in joint.ARMS}
            actions = {}
            for m in joint.ARMS:
                changed = score(bank, ids, [m if i == j else "A" for i in ids])
                actions[m] = {
                    "burst": effect(local[m], local["A"]),
                    "marginal": effect(changed, base),
                    "latency": [p["e2e"] for p in bank[m][0][j]],
                    "busy": local[m]["busy_s"],
                }
            items.append(
                {
                    "window": j,
                    "obs": event["obs"] if event else None,
                    "n": event["action"] if event else 0,
                    "arms": actions,
                }
            )
        paths = [p for j in ids for p in bank["A"][0][j]]
        records.append(
            {
                "client": c,
                "level": level,
                "items": items,
                "base": base,
                "ub": ub,
                "scale": sum(p["x"] + p["y"] for p in paths) / len(paths) / 250,
                "tokens": sum(p["y"] for p in paths),
            }
        )
    return records


def collect(a):
    if a.split == "new":
        raise ValueError("new clients reserved for frozen rollout")
    cases = run.cases(a)
    trees, dispatch, markers = [], [], []
    for c, w in cases.items():
        bank = control(a, c, w)
        for m in run.ARMS:
            bank[m] = read(a, c, w, m)
            dispatch.extend(dict(client=c, arm=m, **rec) for rec in replay(bank, m))
        for j in range(exp.WINDOWS):
            # Verify that the first D disagreement for each P branch also
            # starts from the same candidate set and estimated service costs.
            for pair in (("S", "R"), ("PS", "PR")):
                states = []
                for m in pair:
                    log = bank[m][1]["decode-0"]["phase_gate"]["trajectory"]
                    first = next(
                        (
                            e
                            for e in log
                            if int(e["t"] // exp.PERIOD) == j and e["action"]
                        ),
                        None,
                    )
                    states.append(
                        None
                        if not first
                        else [
                            first[k]
                            for k in ("t", "candidates", "sorted_ids", "free", "x")
                        ]
                    )
                if states[0] != states[1]:
                    raise ValueError("unpaired D conflict")
        if a.split == "teacher":
            trees.extend(teacher(a, c, w, bank))
        for level, ids in blocks(w):
            for j in ids:
                for m in ("UB", *joint.ARMS):
                    for p in bank[m][0][j]:
                        markers.append(
                            dict(client=c, level=level, window=j, arm=m, **p)
                        )
        print("verified", a.split, c, flush=True)
    if trees:
        exp.cal.pin(a.root / "trees.json", trees)
    exp.cal.write(a.root / "dispatch.csv", dispatch)
    exp.cal.write(a.root / "paths.csv", markers)


if __name__ == "__main__":
    collect(run.options())
