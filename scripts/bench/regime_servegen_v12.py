"""Information ceilings and within-client temporal stability. Diagnostics only."""

import csv
import json

import report_servegen_v12 as report

exp = report.exp


def grouped(panel, descriptor):
    result = {}
    for c, l in panel:
        bins = [
            k for k, level in panel if level == l and descriptor[c] == descriptor[k]
        ]
        result[c, l] = report.winner(report.rewards(panel, bins, [l]))
    return result


def panels(a, data):
    sets = [{}, {}, {}]
    for c, w in data.items():
        if w["split"] != "validation":
            continue
        for m in report.MENU:
            groups, _, _ = report.audit.read(
                a.root, f"sg_v12_{c}", m, w["rows"], exp.config(a, m)
            )
            for level in exp.cal.LOADS:
                episodes = [
                    g
                    for i, g in enumerate(groups)
                    if i >= exp.WARM and w["levels"][i] == level
                ]
                for g, table in zip(
                    [episodes, episodes[:3], episodes[3:]], sets, strict=True
                ):
                    table.setdefault((c, level), {})[m] = report.audit.score(g)
    return sets


def diagnostic(a):
    cells, early, late = panels(a, exp.prepare(a))
    profiles = json.loads((a.root / "gauss8.json").read_text())["profiles"]
    with (a.root / "gamma.csv").open() as stream:
        actual = {
            int(r["client"]): float(r["gamma"])
            for r in csv.DictReader(stream)
            if r["method"] == "UB"
            and r["pool"] == "prefill-0"
            and float(r["t"]) == exp.WARM * exp.PERIOD
        }
    identifiers = {c: c for c, _ in cells}
    keys = {
        "load": dict.fromkeys(identifiers, 0),
        "gamma96": {c: profiles[str(c)]["gamma"] for c in identifiers},
        "live120": actual,
        "profile": identifiers,
    }
    rows = []
    choices = {k: {} for k in cells}
    for setting, source, test in [
        ("ceiling", cells, cells),
        ("early_to_late", early, late),
        ("late_ceiling", late, late),
    ]:
        for name, key in keys.items():
            policy = grouped(source, key)
            for k, m in policy.items():
                choices[k][setting + "_" + name] = m
            r = report.summarize(test, policy)
            rows.append(dict(setting=setting, key=name, **r))
            print(
                setting,
                name,
                round(r["delta"], 7),
                round(r["e2e_pct"], 4),
                round(r["p99_pct"], 4),
            )
    exp.cal.write(a.root / "regime.csv", rows)
    exp.cal.write(
        a.root / "regime_actions.csv",
        [
            dict(
                client=c,
                load=l,
                live120=actual[c],
                gamma96=profiles[str(c)]["gamma"],
                **r,
            )
            for (c, l), r in choices.items()
        ],
    )


if __name__ == "__main__":
    diagnostic(exp.options())
