"""Exploratory matched-burst replay. This is NOT a new native launch."""

import csv
import json

import report_servegen_v13 as report

exp, audit, trial = report.exp, report.audit, report.trial


def replay(a):
    data = exp.prepare(a)
    policies = json.loads((a.root / "frozen.json").read_text())["policies"]
    events = list(csv.DictReader((a.root / "live_events.csv").open()))
    states = {(int(r["client"]), int(r["j"])): r["state"] for r in events}
    rows = []
    for c, w in data.items():
        if w["split"] != "validation":
            continue
        ds, trace, spec = report.train.live.stream(a, c, w, policies[str(c)])
        groups, pools, sig = audit.read(a.root / "live", ds, "A", trace, spec)
        native = pools["prefill-0"]["phase_gate"]["subset_events"]
        admitted = set()
        for e in native:
            running, waiting, _, blocked = e["obs"]["pressure"]
            if running > 0 and not waiting and not blocked:
                admitted.add(e["window"])
        if admitted != {
            j for j in range(exp.WINDOWS) if states[c, j] == "running_unqueued"
        }:
            raise ValueError("unexpected feedback")
        refs = {}
        for label in ("SA", "UB"):
            ref, _, base_sig = audit.read(
                exp.ROOT, f"sg_v12_{c}", label, w["rows"], exp.config(a, label)
            )
            if sig != base_sig:
                raise ValueError("stream mismatch")
            refs[label] = ref
        selected = [g if j in admitted else refs["SA"][j] for j, g in enumerate(groups)]
        for level in ("low", "high"):
            periods = [
                j for j in range(exp.WARM, exp.WINDOWS) if w["levels"][j] == level
            ]
            for label, ref in refs.items():
                for method, idx in ((label, periods), (label + "_extra", periods[1:])):
                    s = audit.score([selected[j] for j in idx])
                    b = audit.score([ref[j] for j in idx])
                    rows.append(
                        dict(
                            client=c,
                            level=level,
                            method=method,
                            acted=len(admitted.intersection(idx)),
                            safe=report.bound.allowed(s, b),
                            **report.bound.effect(s, b),
                        )
                    )
    exp.cal.write(a.root / "gated_cells.csv", rows)
    exp.cal.write(a.root / "gated_summary.csv", report.summary(rows))


if __name__ == "__main__":
    replay(trial.options())
