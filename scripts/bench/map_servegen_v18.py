"""Replay native PD trajectories and bound joint decisions at two granularities."""

import argparse
import json
from statistics import mean

import report_servegen_v17 as last
import servegen_v18 as study

audit, exp, old = last.audit, study.exp, last.old
OLD = ("UB", "SA", "SS", "pg", "pgSS")
MENU = (*OLD, "AA", "AS", "US", "pgR")


def read(a, c, w, m):
    if a.split == "teacher" and m in exp.METHODS:
        return (
            *audit.read(exp.ROOT, f"sg_v12_{c}", m, w["rows"], exp.config(a, m)),
            None,
        )
    if a.split == "holdout" and m in study.previous.METHODS:
        return last.read(
            argparse.Namespace(root=study.previous.ROOT, source=a.source), c, w, m
        )
    if a.split == "validation" and m in ("UB", "SA", "pg"):
        return last.ref.native.read(
            argparse.Namespace(root=study.previous.prev.teacher.ROOT, source=a.source),
            c,
            w,
            m,
        )
    ds, rows, spec = study.stream(a, c, w, m)
    return (
        *audit.read(a.root / m, ds, m, rows, spec),
        spec.get("phase_gate", {}).get("subset_actor", {}).get("wait"),
    )


def verify(c, bank):
    if len({b[2] for b in bank.values()}) != 1:
        raise ValueError("different request streams")
    gamma = []
    counts = {}
    for m, (groups, pools, _, cfg) in bank.items():
        if m in ("UB", "US"):
            selected = pools if m == "UB" else {"prefill-0": pools["prefill-0"]}
            for role, p in selected.items():
                audit.check_updates(groups, role, "UB", p["window_records"])
            gamma.extend(dict(r, method=m) for r in audit.gamma_rows(c, "UB", selected))
            if m == "US":
                baseline = bank["UB"][1]["prefill-0"]["window_records"]
                live = selected["prefill-0"]
                if not live["phase_gate"]["prefill_uniboost"] or any(
                    a[key] != b[key]
                    for a, b in zip(live["window_records"], baseline, strict=True)
                    for key in ("window", "t", "gamma", "samples", "gamma_samples")
                ):
                    raise ValueError("mismatched dynamic P ordering")
        if m == "pgR":
            d = pools["decode-0"]["phase_gate"]
            if (
                d["guarded"] != sum(e["confidence"] < 0.60 for e in d["trajectory"])
                or d["guarded"] + d["reorders"] != d["events"]
            ):
                raise ValueError("decode guard mismatch")
        if cfg:
            counts[m] = last.actions(
                groups,
                pools,
                cfg,
                bank["SS" if m in ("pgSS", "pgR") else "SA"][0],
                "pgSS" if m == "pgR" else m,
            )
    return gamma, counts


def choose(rows, menu):
    """One expert, feasible on *every* included load. UB wins ties."""
    feasible = [m for m in menu if all(row[m]["safe"] for row in rows)]
    return max(feasible, key=lambda m: mean(row[m]["gain"] for row in rows))


def collect(a, data, methods):
    cells, updates, cross = [], [], []
    for c, w in data.items():
        bank = {m: read(a, c, w, m) for m in methods[c]}
        gamma, counts = verify(c, bank)
        updates.extend(gamma)
        by_level = []
        for level in last.LOADS:
            ids = [j for j in range(exp.WARM, exp.WINDOWS) if w["levels"][j] == level]
            if a.split == "teacher":
                ids = ids[1:]  # first pair used for event counterfactuals
            scores = {
                m: audit.score([g[j] for j in ids]) for m, (g, *_) in bank.items()
            }
            if any(
                s["n"] != (60 if a.split == "teacher" else 72) for s in scores.values()
            ):
                raise ValueError("incomplete test")
            delta, _ = last.combine(scores)
            meta = {"client": c, "model": w["model"], "level": level}
            if set(MENU) <= bank.keys():
                row = last.interactions(scores)
                for label, l, r in (("arrival", "AA", "AS"), ("dynamic", "UB", "US")):
                    da = scores["SA"]["reward"] - scores[l]["reward"]
                    ds = scores["SS"]["reward"] - scores[r]["reward"]
                    row[label + "_to_short_A"] = da
                    row[label + "_to_short_S"] = ds
                    row[label + "_reverse"] = int(
                        min(da, ds) < -1e-8 and max(da, ds) > 1e-8
                    )
                _, best = last.combine({m: scores[m] for m in MENU})
                cross.append(dict(**meta, **row, oracle=best))
            current = {}
            for m, s in scores.items():
                d = bank[m][1]["decode-0"].get("phase_gate") or {}
                events = [
                    e
                    for e in d.get("trajectory", [])
                    if int(e["t"] // exp.PERIOD) in ids
                ]
                current[m] = dict(
                    **meta,
                    method=m,
                    choice=m,
                    **s,
                    **delta[m],
                    safe=old.bound.allowed(s, scores["UB"]),
                    held_events=sum(counts[m][j][1] for j in ids) if m in counts else 0,
                    decode_events=len(events),
                    guarded=sum(e.get("confidence", 1) < 0.60 for e in events),
                )
            cells.extend(current.values())
            by_level.append(current)
        if set(MENU) <= bank.keys():
            bounds = {"old": OLD, "order": MENU[:-1], "full": MENU}
            if a.split == "holdout":
                bounds.update(v17=study.previous.METHODS, union=tuple(bank))
            for name, menu in bounds.items():
                fixed = choose(by_level, menu)
                for row in by_level:
                    for granularity, m in (
                        ("profile", fixed),
                        ("load", choose([row], menu)),
                    ):
                        cells.append(dict(row[m], method=name + "_" + granularity))
        print("audited", a.split, c, flush=True)
    return cells, updates, cross


def summarize(rows):
    result = []
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == m]
        result.append(
            dict(
                method=m,
                n=len(rr),
                breaches=sum(not r["safe"] for r in rr),
                **{
                    k: mean(r[k] for r in rr)
                    for k in (
                        "gain",
                        *audit.METRICS,
                        *(v + "_pct" for v in audit.METRICS),
                    )
                },
            )
        )
    return result


def report(a):
    cases = study.data(a)
    if a.split == "teacher":
        # Longer decode profiles have only the three original matched trajectories.
        extra = exp.prepare(argparse.Namespace(source=a.source, root=exp.ROOT))
        cases.update(
            {
                c: w
                for c, w in extra.items()
                if w["split"] == "teacher" and c not in cases
            }
        )
        profiles = {
            c: study.previous.old.old.profile(study.previous.old.old.gauss.history(w))
            for c, w in cases.items()
        }
        exp.cal.pin(a.root / "train_profiles.json", profiles)
        methods = {c: MENU if c in study.TEACHER else exp.METHODS for c in cases}
    else:
        import train_servegen_v18 as trainer

        model = trainer.load()
        profiles = json.loads((a.root / "profiles.json").read_text())
        selected = {c: trainer.decide(model, profiles[str(c)]) for c in cases}
        exp.cal.write(
            a.root / "predictions.csv",
            [
                dict(
                    client=c,
                    method=m,
                    selected=int(selected[c] == m),
                    **dict(zip(trainer.HEADS, values, strict=True)),
                )
                for c in cases
                for m, values in zip(
                    MENU,
                    trainer.predict(model, trainer.features(profiles[str(c)])),
                    strict=True,
                )
            ],
        )
        exp.cal.pin(
            a.root / "decisions.json",
            {"router": exp.sg.sha(study.ROOT / "router.json"), "selected": selected},
        )
        methods = {c: (*MENU, "risk", "committee") for c in cases}
        if a.split in ("validation", "fresh"):
            methods = {
                c: tuple(
                    dict.fromkeys(
                        (
                            "UB",
                            "SA",
                            "pg",
                            *(("SS",) if m in ("pgSS", "pgR") else ()),
                            m,
                        )
                    )
                )
                for c, m in selected.items()
            }
            jobs = [
                (c, cases[c], m)
                for c, menu in methods.items()
                for m in menu
                if a.split == "fresh" or m not in ("UB", "SA", "pg")
            ]
            if jobs:
                study.previous.prev.v15.launch(a, jobs, study.stream)
    cells, gamma, cross = collect(a, cases, methods)
    if a.split == "teacher":
        exp.cal.pin(a.root / "labels.json", [r for r in cells if r["method"] in MENU])
    else:
        cells.extend(
            [
                dict(r, method="V18")
                for r in cells
                if r["method"] == selected[r["client"]]
            ]
        )
    common = [r for r in cells if a.split != "teacher" or r["client"] in study.TEACHER]
    for name, rows in (
        ("cells", cells),
        ("gamma", gamma),
        ("interactions", cross),
        ("summary", summarize(common)),
    ):
        if rows:
            exp.cal.write(a.root / (name + ".csv"), rows)


if __name__ == "__main__":
    report(study.options())
