"""Validate matched launches, Gauss8 actor decisions and PD interactions."""

from statistics import mean

import report_compare_servegen_v16 as ref
import servegen_v17 as study

exp, old, audit = study.exp, study.old, study.old.audit
LOADS = ("low", "high")


def read(a, c, w, method):
    ds, rows, spec = study.stream(a, c, w, method)
    groups, pools, sig = audit.read(a.root / method, ds, method, rows, spec)
    if method == "UB":
        for role, p in pools.items():
            audit.check_updates(groups, role, method, p["window_records"])
    cfg = spec.get("phase_gate", {}).get("subset_actor", {}).get("wait")
    return groups, pools, sig, cfg


def actions(groups, pools, cfg, control, method):
    counts = []
    log = pools["prefill-0"]["phase_gate"]["subset_events"]
    ref.replay_v16(pools, cfg)
    for j, (g, b) in enumerate(zip(groups, control, strict=True)):
        events = [e for e in log if e["window"] == j]
        retired = False
        for k, e in enumerate(events):
            if e["index"] != k or e["obs"]["index"] != k:
                raise ValueError("event order mismatch")
            if method == "committee":
                if e["obs"]["retired"] != retired:
                    raise ValueError("missed retirement")
                retired = retired or e["obs"]["offered"]
        if method == "pgSS":
            # SS learns from past completions. Check its own live prefix, since
            # preceding P interventions can change D's completion history.
            for e in events:
                candidates = set(e["candidates"])
                members = [i for i, r in enumerate(g) if r["request_id"] in candidates]
                now = e["t"]
                if (
                    len(members) != len(candidates)
                    or abs(min(g[i]["p_start"] for i in members) - now) > 1e-8
                ):
                    raise ValueError("incorrect SS candidate set")
                if [g[i]["x"] for i in members] != e["obs"]["prompt"] or any(
                    (g[i]["p_start"] > now + 1e-8) != (g[i]["request_id"] in e["held"])
                    for i in members
                ):
                    raise ValueError("unexpected SS deferral")
        else:
            states, _ = old.verify_native(b, g, log, j, policy=cfg)
            for state, block in zip(states, old.t.events(b)):
                ref.native.prev.check(state, b, block)
        counts.append(
            (
                len(events),
                sum(bool(e["action"]) for e in events),
                sum(bool(e["action"]) and e["index"] > 0 for e in events),
            )
        )
    return counts


def combine(scores):
    # Crossing discrete expert policies at a fixed client and load, each with
    # its own entire native history. No window stitching for adaptive D.
    delta = {m: old.bound.effect(v, scores["UB"]) for m, v in scores.items()}
    feasible = [m for m in scores if old.bound.allowed(scores[m], scores["UB"])]
    best = max(feasible, key=lambda m: scores[m]["reward"])
    return delta, best


def interactions(scores):
    def contrast(left, right):
        return scores[left]["reward"] - scores[right]["reward"]

    a = contrast("pg", "SA")
    s = contrast("pgSS", "SS")
    normal, active = contrast("SS", "SA"), contrast("pgSS", "pg")
    return {
        "admit_arrival": a,
        "admit_short": s,
        "interaction": s - a,
        "reverse": int(min(a, s) < -1e-8 and max(a, s) > 1e-8),
        "decode_normal": normal,
        "decode_pg": active,
        "decode_reverse": int(
            min(normal, active) < -1e-8 and max(normal, active) > 1e-8
        ),
    }


def collect(a, customers, methods):
    cells, updates, interaction, batches = [], [], [], []
    for c, w in customers.items():
        bank = {m: read(a, c, w, m) for m in methods}
        if len({b[2] for b in bank.values()}) != 1:
            raise ValueError("different native streams")
        updates.extend(audit.gamma_rows(c, "UB", bank["UB"][1]))
        counts = {
            m: actions(groups, pools, cfg, bank["SS" if m == "pgSS" else "SA"][0], m)
            for m, (groups, pools, _, cfg) in bank.items()
            if cfg
        }
        for level in LOADS:
            ids = [j for j in range(exp.WARM, exp.WINDOWS) if w["levels"][j] == level]
            scores = {m: audit.score([bank[m][0][j] for j in ids]) for m in bank}
            if any(v["n"] != 72 for v in scores.values()):
                raise ValueError("unbalanced test")
            delta, best = combine(scores)
            meta = {"client": c, "model": w["model"], "level": level}
            for j in ids:
                group_scores = {m: audit.score([bank[m][0][j]]) for m in methods}
                batches.append({**meta, "period": j, **interactions(group_scores)})
            interaction.append(
                {
                    **meta,
                    **interactions(scores),
                    "oracle": best,
                    "oracle_gain": delta[best]["gain"],
                }
            )
            for m in [*methods, "oracle"]:
                choice = best if m == "oracle" else m
                s = scores[choice]
                events, acted, later = [
                    sum(counts[choice][j][k] for j in ids) if choice in counts else 0
                    for k in range(3)
                ]
                cells.append(
                    {
                        **meta,
                        "method": m,
                        "choice": choice,
                        "events": events,
                        "acted": acted,
                        "later": later,
                        "safe": old.bound.allowed(s, scores["UB"]),
                        **delta[choice],
                        **s,
                    }
                )
        print("audited", c, flush=True)
    return cells, updates, interaction, batches


def report(a):
    if a.clients or tuple(a.methods.split(",")) != study.METHODS:
        raise ValueError("report requires all cases")
    customers = study.customers(a)
    cells, gamma, interaction, batches = collect(a, customers, study.METHODS)
    order = ref.boost_order(customers, gamma, pools=("prefill-0",))
    summary = ref.native.prev.prior.summarize(cells, True)
    for row in summary:
        selected = [
            v
            for v in cells
            if v["method"] == row["method"] and row["level"] in (v["level"], "all")
        ]
        row["events"] = sum(r["events"] for r in selected)
        for k in audit.METRICS:
            row[k] = mean(r[k] for r in selected)
    if len(cells) != 64 or len(gamma) != 184 or len(order) != 48:
        raise ValueError("incomplete V17 audit")
    for name, rows in (
        ("cells", cells),
        ("gamma", gamma),
        ("interactions", interaction),
        ("batches", batches),
        ("order", order),
        ("summary", summary),
    ):
        exp.cal.write(a.root / (name + ".csv"), rows)


if __name__ == "__main__":
    report(study.options())
