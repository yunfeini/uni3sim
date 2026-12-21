"""Upper bound for a single P intervention on a fixed D rollout, V5 validation only."""

from statistics import mean

import report_servegen_v11 as report
import servegen_credit as credit
import supplement_servegen_v5 as supplement

study = report.study


def triggers(trajectory):
    """Stop once, using only pressure seen at or before a competition."""
    first = {"first": -1, "blocked": -1, "pressure": -1, "clear": -1}
    for i, event in enumerate(trajectory):
        running, waiting, reserved, blocked = event["pressure"]
        conditions = (True, blocked, running + waiting + reserved >= 1, not blocked)
        for rule, active in zip(first, conditions, strict=True):
            if active and first[rule] == -1:
                first[rule] = i
    return first


def effect(base, chosen):
    return {
        "gain": chosen["reward"] - base["reward"],
        **{
            m + "_pct": 100 * (chosen["metrics"][m] / base["metrics"][m] - 1)
            for m in report.METRICS
        },
    }


def analyze(a):
    primary = credit.verified(a.source, "interventions")
    extra = credit.verified(
        a.source, "supplement", extra_specs=supplement.plan(a.source, primary)
    )
    for key, branches in extra.items():
        if branches.keys() & primary[key].keys():
            raise ValueError("duplicate intervention")
        primary[key].update(branches)
    events = credit.events(primary)
    bounds = []
    rules = []
    for (ds, _, _, load), g in sorted(primary.items()):
        for d in range(2):
            base = g[f"d{d}_-1"]
            matched = [e for e in events if e["dataset"] == ds and e["d"] == d]
            trajectory = base["pools"]["prefill"]["trajectory"]
            count = len(trajectory)
            if any(t["action"] != 0 for t in trajectory):
                raise ValueError("expected arrival on base path")
            if sorted(e["index"] for e in matched) != list(range(count)):
                raise ValueError("missing reachable flip")
            policy = max(range(-1, count), key=lambda i: g[f"d{d}_{i}"]["reward"])
            best = g[f"d{d}_{policy}"]
            bounds.append(
                {
                    "dataset": ds,
                    "load": load,
                    "decode": "S" if d else "A",
                    "events": count,
                    "changed_set": sum(e["changed_set"] for e in matched),
                    "index": policy,
                    "base_reward": base["reward"],
                    "best_reward": best["reward"],
                    **effect(base, best),
                }
            )
            for rule, index in triggers(trajectory).items():
                rules.append(
                    {
                        "dataset": ds,
                        "load": load,
                        "decode": "S" if d else "A",
                        "rule": rule,
                        "index": index,
                        **effect(base, g[f"d{d}_{index}"]),
                    }
                )
    aligned = []
    for info, left, right in credit.contrasts(events):
        scores = {
            "AA": left["reward"],
            "SA": left["alternate"],
            "AS": right["reward"],
            "SS": right["alternate"],
        }
        bonus = report.interaction(scores)["value_d_known"]
        aligned.append({**info, "value_d_known": bonus})
    for table, name in (
        (aligned, "matched_events"),
        (bounds, "one_flip"),
        (rules, "triggers"),
    ):
        study.cal.write(a.root / (name + ".csv"), table)
    print(
        len(events),
        len(aligned),
        sum(e["informative"] for e in aligned),
        sum(e["reversal"] for e in aligned),
        mean(e["value_d_known"] for e in aligned),
    )
    for d in ("A", "S"):
        group = [r for r in bounds if r["decode"] == d]
        print(
            d,
            sum(r["gain"] > 1e-8 for r in group),
            mean(r["gain"] for r in group),
            *[mean(r[m + "_pct"] for r in group) for m in report.METRICS],
        )


if __name__ == "__main__":
    analyze(study.options())
