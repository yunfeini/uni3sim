"""Reconstruct stopping trajectories and check native admissions against UB."""

import json
from collections import defaultdict
from statistics import mean

import servegen_v20 as run

from src.serving.schedule.policy import decode_event as actor

audit, exp, root = run.audit, run.exp, run.ROOT
MENU = tuple(run.PROBES)
EPS = 1e-8


def events(g, cfg):
    windows = defaultdict(list)
    for e in g["trajectory"]:
        j = e["window"]
        bucket = (j, e["completed"] // cfg["refresh"]) if "refresh" in cfg else j
        seen = windows[bucket]
        o = e["obs"]
        candidates = e["candidates"]
        i, k = e["pair"]
        if (
            not 0 <= i < o["free"] <= k < len(candidates) == o["waiting"]
            or len(set(candidates)) != len(candidates)
            or o["old"][1] <= o["new"][1]
            or not 0 <= o["confidence"] <= 1
            or o["index"] != len(seen)
            or len(seen) >= cfg["limit"]
            or seen
            and (seen[-1]["action"] or seen[-1]["t"] > e["t"])
            or abs(j - int((e["t"] + 1e-12) // exp.PERIOD))
            or e["action"] != actor.choose(o, cfg)
        ):
            raise ValueError(("invalid swap", e))
        plan = candidates.copy()
        if e["action"]:
            plan[i], plan[k] = plan[k], plan[i]
        actual = set(candidates) & set(e["dispatch"])
        if actual != set(plan[: o["free"]]):
            raise ValueError(("wrong actual admission", actual, e))
        seen.append(e)
    if g["reorders"] != sum(e["action"] for e in g["trajectory"]) or g["events"] != len(
        g["trajectory"]
    ):
        raise ValueError("wrong swap counts")
    return windows


def paired(control, live, cutoff=float("inf")):
    for a, b in zip(control, live, strict=True):
        if any(a[k] != b[k] for k in ("request_id", "x", "y", "arrival")):
            raise ValueError("different requests")
        for k in ("p_start", "p_end", "handoff", "finish"):
            if min(a[k], b[k]) < cutoff - EPS and abs(a[k] - b[k]) > EPS:
                raise ValueError(("prefix drift", k, a, b, cutoff))
        if cutoff == float("inf"):
            for k in (*audit.STAGES, "e2e", "ttft", "tpot"):
                if a[k] != b[k] and (None in (a[k], b[k]) or abs(a[k] - b[k]) > EPS):
                    raise ValueError(("control drift", k, a, b))


def verify_window(reference, actual, cfg):
    arm = "keep"
    for i, e in enumerate(reference):
        if actor.choose(e["obs"], cfg):
            arm = MENU[i + 1]
            break
    length = len(reference) if arm == "keep" else MENU.index(arm)
    if len(actual) != length:
        raise ValueError(("truncated decision sequence", length, actual))
    for x, y in zip(reference[:length], actual, strict=True):
        for k in ("t", "window", "candidates", "pair", "obs"):
            if x[k] != y[k]:
                raise ValueError(("unpaired prefix", k, x, y))
    return arm


def read(a, c, w, m, ub):
    ds, rows, spec = run.stream(a, c, w, m)
    groups, pools, sig = audit.read(a.root / m, ds, m, rows, spec)
    if sig != ub[2]:
        raise ValueError("trace drift")
    for role, p in pools.items():
        if "window_records" not in p and role == "decode-0" and m != "live":
            # The first probe workers started before D window logging.
            continue
        audit.check_updates(groups, role, "UB", p["window_records"])
        audit.gamma_rows(c, "UB", {role: p})
    cfg = spec["phase_gate"]["decode_event"]
    d = pools["decode-0"]
    ev = events(d["phase_gate"], cfg)
    print(
        c,
        m,
        "conflicts",
        sum(map(len, ev.values())),
        "D gamma records",
        len(d.get("window_records", [])),
        flush=True,
    )
    return groups, ev, cfg


def bank(a, c, w, methods):
    ub = run.prev.read(a.reference, c, w, "UB")
    audit.gamma_rows(c, "UB", ub[1])
    for role, p in ub[1].items():
        audit.check_updates(ub[0], role, "UB", p["window_records"])
    data = {}
    records = {}
    for m in methods:
        if m in MENU[1:] and all(len(v) <= run.PROBES[m] for v in records.values()):
            # No trajectory ever reaches this ordinal. A later probe is inert.
            data[m] = data["keep"]
            continue
        groups, windows, cfg = read(a, c, w, m, ub)
        data[m] = groups
        if m == "keep":
            records = windows
        for j, g in enumerate(groups):
            arm = verify_window(records[j], windows[j], cfg)
            paired(ub[0][j], g, windows[j][-1]["t"] if arm != "keep" else float("inf"))
            if m == "live" and arm in data:
                paired(data[arm][j], g)
    return data, records


def difference(s, b):
    # A short burst may have zero or no measurable inter-token time.
    return dict(
        gain=s["reward"] - b["reward"],
        safe=run.prev.old.bound.allowed(s, b),
        **{
            k + "_pct": 100 * (s[k] / b[k] - 1) if b[k] and s[k] is not None else None
            for k in audit.METRICS
        },
        **{k + "_ms": 1000 * (s[k] - b[k]) for k in audit.STAGES},
    )


def make_record(c, level, ids, data, records, profile):
    base = [data["keep"][i] for i in ids]
    paths = [p for g in base for p in g]
    ub = audit.score(base)
    items = []
    for t, j in enumerate(ids):
        local = audit.score([base[t]])
        arms = {}
        for m in MENU:
            g = data[m][j]
            s = audit.score([g])
            score = audit.score(base[:t] + [g] + base[t + 1 :])
            arms[m] = {
                "latency": [p["e2e"] for p in g],
                "busy": s["busy_s"],
                "burst": difference(s, local),
                "marginal": difference(score, ub),
                "changed": sum(
                    abs(p["finish"] - b["finish"]) > EPS
                    for p, b in zip(g, base[t], strict=True)
                ),
            }
        items.append(
            {"window": j, "n": len(records[j]), "events": records[j], "arms": arms}
        )
    return {
        "client": c,
        "level": level,
        "profile": profile,
        "items": items,
        "ub": ub,
        "scale": mean(p["x"] + p["y"] for p in paths) / 250,
        "tokens": sum(p["y"] for p in paths),
    }


def collect(a):
    cases = run.data(a)
    profiles = json.loads((a.root / "profiles.json").read_text())
    records = []
    for c, w in cases.items():
        data, events_by_window = bank(a, c, w, MENU)
        for level, ids in run.prev.blocks(w):
            for j in ([i for i in range(exp.WARM) if w["levels"][i] == level], ids):
                records.append(
                    make_record(c, level, j, data, events_by_window, profiles[str(c)])
                )
    exp.cal.pin(a.root / "map.json", records)


def complete(a):
    cases = run.data(a)
    work = []
    for c, w in cases.items():
        _, ev = bank(a, c, w, ("keep",))
        for m in MENU[1:]:
            if any(len(v) > run.PROBES[m] for v in ev.values()):
                work.append((c, w, m))
    if work:
        run.old.study.previous.prev.v15.launch(a, work, run.stream)
    collect(a)


if __name__ == "__main__":
    args = run.options()
    if args.split in ("new", "fresh"):
        complete(args)
    else:
        collect(args)
