"""Audit native PD streams, recompute both gamma series and verify routing."""

import csv
from collections import defaultdict

import numpy as np
import train_servegen_v22 as train

study, upper, root = train.study, train.upper, train.root
sim, old, exp = study.sim, study.old, study.exp
table, audit = old.table, old.audit
METHODS = ("UB", "V20", "V21", "Roll", "V22")


def read(path):
    with (root / path).open() as f:
        return list(csv.DictReader(f))


def gamma_groups(paths, role, stats):
    records = stats["window_records"]
    if (
        stats["windows_finalized"] != len(records)
        or stats["window_sec"] != 10
        or all(w["gamma"] == 0.1 for w in records)
    ):
        raise ValueError("missing parameter updates")
    d = role == "decode-0"
    clock = "finish" if d else "p_end"
    order = sorted(
        [r for r in paths if not d or r["handed_off"]], key=lambda r: r[clock]
    )
    result = []
    cursor = 0
    for j, w in enumerate(records):
        if w["window"] != j or w["t"] != 10 * (j + 1):
            raise ValueError("wrong gamma boundary")
        end = cursor + w["samples"]
        # Controller completion callbacks append the current sample before
        # advancing the window. Use the recorded count at a boundary step.
        if end > len(order) or end < len(order) and order[end][clock] < w["t"] - 1e-8:
            raise ValueError(("lost completion", role, j))
        if (
            end > cursor
            and order[end - 1][clock] > w["t"] + 1e-8
            and end - cursor > 1
            and order[end - 2][clock] > w["t"] + 1e-8
        ):
            raise ValueError(("future completions", role, j))
        result.append(order[cursor:end])
        cursor = end
    result.append(order[cursor:])
    audit.check_updates(result, role, "UB", records)
    return result


def check_route(events, profile, n, model):
    if not events:
        return
    rule = (
        upper.route(events[0]["obs"], profile, model)
        if model["kind"] == "hierarchy"
        else "renew"
    )
    for e in events:
        obs = e["obs"]
        if obs["arm"] != rule or obs["history_size"] != n:
            raise ValueError("router drift")
        for side in ("prefill", "decode"):
            np.testing.assert_allclose(
                obs["window_profile"][side]["log_q"],
                profile[side]["log_q"],
                atol=1e-9,
                rtol=0,
            )


def native(a, c, w, m):
    if a.split in ("validation", "pressure") and m in ("UB", "V20", "V21"):
        ref, _ = old.load(a.split)
        groups, ev, sig = old.read(
            ref, c, w, {"UB": "UB", "V20": "renew", "V21": "actor"}[m]
        )
        return [p for g in groups for p in g], ev, sig
    ds, rows, spec = sim.stream(a, c, w, m)
    (paths,), pools, sig = audit.read(a.root / m, ds, m, rows, spec, continuous=True)
    for role, p in pools.items():
        groups = gamma_groups(paths, role, p)
        if role == "decode-0":
            batches = groups
    events = defaultdict(list)
    if m != "UB":
        gate = pools["decode-0"]["phase_gate"]
        cfg = spec["phase_gate"]["decode_event"]
        table.events(gate, cfg)
        for e in gate["trajectory"]:
            events[e["window"]].append(e)
        history = []
        for j, g in enumerate(batches):
            ev = events[j]
            old.check_state(paths, ev, cfg)
            if ev and m in ("Roll", "V22", "V22b"):
                if any(
                    p["finish"] > ev[0]["t"] + 1e-8
                    for group in batches[:j]
                    for p in group
                ):
                    raise ValueError("lookahead")
                check_route(
                    ev,
                    upper.rolling(history, cfg["profile"]),
                    sum(map(len, history)),
                    cfg["model"],
                )
            history = upper.append_window(history, [(p["x"], p["y"]) for p in g])
        if any(j >= len(batches) for j in events):
            raise ValueError("unknown window")
    return paths, events, sig


def row(client, level, m, groups, events, base):
    scores = audit.score(groups)
    return dict(
        client=client,
        level=level,
        method=m,
        events=len(events),
        swaps=sum(e["action"] for e in events),
        **scores,
        **table.difference(scores, base),
    )


def continuous(a, c, w, bank):
    start = sim.PREFIX
    n = sim.COUNT if a.split == "long" else sim.sim.previous.COUNT
    base = bank["UB"][0]
    if len(base) != start + n:
        raise ValueError("wrong continuous stream")
    reference = audit.score([base[start:]])
    output = []
    windows = []
    for m, (paths, events, _) in bank.items():
        if max(p["finish"] for p in paths[:start]) >= 240:
            raise ValueError("warm carryover")
        ev = [e for j in sorted(events) for e in events[j]]
        table.paired(
            base, paths, next((e["t"] for e in ev if e["action"]), float("inf"))
        )
        record = row(w["client"], c, m, [paths[start:]], ev, reference)
        # The legacy wall_tps assumes one 10-second period per drained batch.
        # A continuous episode is scored from its first arrival to final drain.
        record.pop("wall_tps")
        output.append(record)
        last = int(max(p["finish"] for p in paths) // 10)
        for j in range(start, last + 1):
            lo = j * 10.0
            hi = min(lo + 10, max(p["finish"] for p in paths))
            done = [p for p in paths if lo <= p["finish"] < lo + 10]
            arrivals = [p for p in paths if lo <= p["arrival"] < lo + 10]
            windows.append(
                {
                    "method": m,
                    "window": j,
                    "elapsed": hi - lo,
                    "arrivals": len(arrivals),
                    "finished": len(done),
                    "carry": sum(p["arrival"] < lo <= p["finish"] for p in paths),
                    "pending": sum(p["p_end"] < lo <= p["handoff"] for p in paths),
                    "events": len(events[j]),
                    "swaps": sum(e["action"] for e in events[j]),
                    "choice": (
                        "Roll" if m == "Roll" else events[j][0]["obs"].get("arm", m)
                    )
                    if events[j]
                    else "none",
                    "tokens": sum(p["y"] for p in done),
                    "history": events[j][0]["obs"].get("history_size", 0)
                    if events[j]
                    else 0,
                }
            )
    if a.split == "long":
        for m in bank:
            sub = [r for r in windows if r["method"] == m]
            if (
                sum(r["arrivals"] for r in sub) != n
                or sum(r["finished"] for r in sub) != n
                or len(sub) < 3
            ):
                raise ValueError("incomplete continuous schedule")
        exp.cal.write(a.root / "windows.csv", windows)
    return output


def drained(a, c, w, bank):
    cohorts = {
        m: [paths[i : i + 36] for i in range(0, len(paths), 36)]
        for m, (paths, _, _) in bank.items()
    }
    output = []
    for m, gs in cohorts.items():
        for j, g in enumerate(gs):
            if (
                len(g) != 36
                or min(p["arrival"] for p in g) < 10 * j
                or max(p["finish"] for p in g) >= (j + 1) * 10
            ):
                raise ValueError("overlapping cohorts")
            events = bank[m][1][j]
            table.paired(
                cohorts["UB"][j],
                g,
                next((e["t"] for e in events if e["action"]), float("inf")),
            )
        for level in ("low", "high"):
            ids = [j for j, v in enumerate(w["levels"]) if v == level]
            if len(ids) != 4:
                raise ValueError("missing replicates")
            base = audit.score([cohorts["UB"][j] for j in ids])
            ev = [e for j in ids for e in bank[m][1][j]]
            record = row(c, level, m, [gs[j] for j in ids], ev, base)
            if m in ("V22", "V22b"):
                method = "six" if m == "V22b" else m
                expected = next(
                    r
                    for r in read(a.split + "/expanded.csv")
                    if r["method"] == method
                    and int(r["client"]) == c
                    and r["level"] == level
                )
                menu = (*upper.MENU, "Roll")
                for j, k in zip(ids, map(int, expected["choice"].split()), strict=True):
                    arm = menu[k]
                    if bank[m][1][j] and arm != bank[m][1][j][0]["obs"]["arm"]:
                        raise ValueError("native routing mismatch")
                    if arm == "renew":
                        arm = "V20"
                    if arm in cohorts:
                        alt = cohorts[arm][j]
                    elif a.split == "validation":
                        ref, _ = old.load(a.split)
                        alt = old.read(ref, c, w, arm)[0][j]
                    else:
                        alt = native(a, c, w, arm)[0][j * 36 : (j + 1) * 36]
                    table.paired(alt, gs[j])
                if abs(record["gain"] - float(expected["gain"])) > 1e-8:
                    raise ValueError("expanded map mismatch")
            output.append(record)
    return output


def report(a):
    if a.split == "teacher":
        raise ValueError("use expand_servegen_v22.py for teacher results")
    out = []
    windows = []
    for c, w in sim.data(a).items():
        methods = (*METHODS, "V22b") if "V22b" in a.methods.split(",") else METHODS
        bank = {}
        for m in methods:
            bank[m] = native(a, c, w, m)
            if bank[m][2] != bank["UB"][2]:
                raise ValueError("trace mismatch")
            for j, ev in bank[m][1].items():
                if ev and m in ("V22", "Roll", "V22b"):
                    o = ev[0]["obs"]
                    windows.append(
                        {
                            "client": w["client"],
                            "level": w["levels"][j]
                            if a.split in ("validation", "unseen")
                            else c,
                            "window": j,
                            "method": m,
                            "choice": "Roll" if m == "Roll" else o["arm"],
                            "history": o["history_size"],
                            "pending": o["kv"]["pending"],
                            "events": len(ev),
                            "swaps": sum(e["action"] for e in ev),
                            "q50": o["window_profile"]["decode"]["log_q"][1],
                            "q99": o["window_profile"]["decode"]["log_q"][4],
                        }
                    )
            print(a.split, c, m, "verified", flush=True)
        out.extend(
            (continuous if a.split in ("pressure", "long") else drained)(a, c, w, bank)
        )
    exp.cal.write(a.root / "cells.csv", out)
    exp.cal.write(a.root / "routes.csv", windows)


if __name__ == "__main__":
    report(sim.options())
