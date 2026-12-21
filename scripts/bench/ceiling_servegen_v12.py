"""Paired, one-request deferral bounds on native hardware-model rollouts."""

from statistics import mean

import audit_servegen_v12 as audit
import intervene_servegen_v12 as trial

exp = trial.exp
EPS = 1e-8


def first_pressure(group, kind):
    """Replay a stopping rule from the unmodified prefix, before any intervention."""
    key = "p_start" if kind == "P" else "p_end"
    for t in sorted({p[key] for p in group}):
        candidates = [
            i
            for i, p in enumerate(group)
            if abs(p[key] - t) < EPS and (kind == "P" or p["handed_off"])
        ]
        # Include any earlier P completions still awaiting KV or D service.
        # Only membership at t is used, never the future completion time.
        downstream = sum(p["p_end"] < t - EPS and p["finish"] > t + EPS for p in group)
        if downstream >= 4 and len(candidates) >= 2:
            return max(candidates, key=lambda i: group[i]["x"])
    return -1


def effect(s, b):
    return dict(
        gain=s["reward"] - b["reward"],
        **{m + "_pct": 100 * (s[m] / b[m] - 1) for m in audit.METRICS},
        **{m + "_ms": 1000 * (s[m] - b[m]) for m in audit.STAGES},
    )


def allowed(s, b):
    return s["p99"] <= 1.01 * b["p99"] and s["out_tps"] >= 0.99 * b["out_tps"]


def evaluate(groups):
    if len(groups) != len(trial.ACTIONS):
        raise ValueError("probe grid incomplete")
    base = groups[0]
    scores = {}
    for (kind, i), group in zip(trial.ACTIONS, groups, strict=True):
        d = [
            {
                k: p[k] - p["arrival"] - (b[k] - b["arrival"])
                for k in ("p_start", "p_end", "handoff", "finish")
            }
            for p, b in zip(group, base, strict=True)
        ]
        if any(
            (p["x"], p["y"]) != (b["x"], b["y"])
            or abs(
                (p["arrival"] - group[0]["arrival"])
                - (b["arrival"] - base[0]["arrival"])
            )
            > EPS
            for p, b in zip(group, base, strict=True)
        ):
            raise ValueError("request mismatch")
        if kind == "check":
            if any(abs(v) > EPS for row in d for v in row.values()):
                raise ValueError("control replay drift")
            continue
        key = "handoff" if kind == "H" else "p_start"
        changed = i >= 0 and d[i][key] > EPS
        if i >= 0 and d[i][key] < -EPS:
            raise ValueError("inconsistent intervention")
        if i >= 0:
            # No earlier action should be affected. H only changes transfer
            # admission; subsequent P scheduling may be affected via KV.
            t = base[i][key]
            if any(
                abs(row[k]) > EPS
                for p, row in zip(base, d, strict=True)
                for k in row
                if p[k] < t - EPS
            ):
                raise ValueError("divergent prefix")
        result = audit.score([group])
        scores[kind, i] = dict(
            kind=kind,
            index=i,
            changed=int(changed),
            target_delay_ms=1000 * d[i][key] if changed else 0.0,
            **result,
        )
    b = scores["base", -1]
    if any(
        not s["changed"] and abs(s["reward"] - b["reward"]) > EPS
        for s in scores.values()
    ):
        raise ValueError("inconsistent no-op")
    best = {}
    for label, options in [
        ("P", {"P"}),
        ("H", {"H"}),
        ("either", {"P", "H"}),
        ("safe", {"P", "H"}),
    ]:
        valid = [
            s
            for s in scores.values()
            if (s["kind"] in options or s is b) and (label != "safe" or allowed(s, b))
        ]
        peak = max(s["reward"] for s in valid)
        best[label] = next(s for s in valid if s["reward"] >= peak - EPS)
    for kind in ("P", "H"):
        idx = first_pressure(base, kind)
        best["pressure_" + kind] = b if idx == -1 else scores[kind, idx]
    return (
        [dict(**s, **effect(s, b)) for s in scores.values()],
        [
            dict(
                rule=name,
                kind=s["kind"],
                index=s["index"],
                violation=int(not allowed(s, b)),
                **effect(s, b),
            )
            for name, s in best.items()
        ],
    )


def information(rows):
    """Extra hindsight value of selecting different targets under two D rules."""
    alternatives = {}
    for r in rows:
        k = r["client"], r["load"]
        targets = alternatives.setdefault(k, {})
        values = targets.setdefault((r["kind"], r["index"]), {})
        if r["decode"] in values:
            raise ValueError("duplicate D branch")
        values[r["decode"]] = r["gain"]
    summary = []
    for (c, level), targets in alternatives.items():
        if any(set(v) != {"A", "S"} for v in targets.values()):
            raise ValueError("unpaired D branch")
        shared = max(mean(v.values()) for v in targets.values())
        known = mean(max(v[d] for v in targets.values()) for d in ("A", "S"))
        summary.append(
            {
                "client": c,
                "load": level,
                "shared": shared,
                "known": known,
                "extra": known - shared,
            }
        )
    return summary


def analyze(a, data):
    rows = []
    choices = []
    for c, w in data.items():
        if w["split"] != "validation":
            continue
        for level in exp.cal.LOADS:
            ds = f"sg_probe_{c}_{level}"
            signatures = set()
            for m in ("A", "S"):
                inputs, spec = trial.probe(a, w, level, m)
                groups, _, sig = audit.read(a.root / "probes", ds, m, inputs, spec)
                signatures.add(sig)
                branches, rules = evaluate(groups)
                for table, batch in ((rows, branches), (choices, rules)):
                    table.extend(
                        dict(client=c, load=level, decode=m, **r) for r in batch
                    )
            if len(signatures) != 1:
                raise ValueError("unaligned input")
    exp.cal.write(a.root / "interventions.csv", rows)
    exp.cal.write(a.root / "best_interventions.csv", choices)
    exp.cal.write(a.root / "decode_information.csv", information(rows))
    for d in ("A", "S"):
        for label in ("P", "H", "either", "safe", "pressure_P", "pressure_H"):
            active = [r for r in choices if r["decode"] == d and r["rule"] == label]
            print(
                d,
                label,
                sum(r["gain"] > EPS for r in active),
                sum(r["violation"] for r in active),
                *[
                    round(mean(r[k] for r in active), 6)
                    for k in ("gain", *[m + "_pct" for m in audit.METRICS])
                ],
            )


if __name__ == "__main__":
    args = exp.options()
    analyze(args, exp.prepare(args))
