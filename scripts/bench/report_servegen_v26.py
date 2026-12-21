"""Re-audit V26 decisions and handoffs, prequential paired value accuracy, common test baselines."""

import json

import numpy as np
import report_servegen_v25 as old
import train_servegen_v26 as train
import validate_servegen_v26 as validation

study = train.sim
root = study.ROOT
read = old.read


def audit_training():
    updates = read(root / "updates.csv")
    if [(int(d["step"]), d["role"]) for d in updates] != [
        (s, r) for s in range(study.STEPS) for r in train.ROLES
    ]:
        raise ValueError("missing update")
    critic = train.CounterfactualCritic()
    pairs = []
    for step in range(study.STEPS):
        a, data = study.grid(step)
        groups = list(study.sim.episodes(a, data, "live", True))
        for *_, ev in groups:
            validation.audit_history(ev)
        for role in train.ROLES:
            local = [e for *_, ev in groups for e in ev if e["role"] == role]
            d = next(d for d in updates if d["role"] == role and int(d["step"]) == step)
            if (
                int(d["events"]) != len(local)
                or int(d["truncated"])
                != sum(len(e["selected"]) < e["free"] for e in local)
                or float(d["delta"]) <= 0
            ):
                raise ValueError("training evidence mismatch")
        rows = json.loads((a.root / "paired.json").read_text())
        observed = {}
        for method, role in zip(("pairP", "pairD"), train.ROLES, strict=True):
            subset = {
                c: w
                for c, w in data.items()
                if (a.root / method / "pd_disagg" / f"sg_feedback_{c}").is_dir()
            }
            for alt in study.sim.episodes(a, subset, method, True):
                c = alt[0]["client"]
                j = alt[0]["window"]
                main = next(
                    g for g in groups if g[0]["client"] == c and g[0]["window"] == j
                )
                if j < 2:
                    if main[1:] != alt[1:]:
                        raise ValueError("history drift before probe window")
                    continue
                item = train.intervention(main, alt, role)
                if item is not None:
                    observed[c, role] = item
        if len(observed) != len(rows):
            raise ValueError("missing paired evidence")
        examples = []
        for row in rows:
            x = np.array(row["features"])
            y = np.array(row["target"])
            i, feature, target = observed.pop((row["client"], row["role"]))
            if i != row["event"]:
                raise ValueError("wrong intervention")
            np.testing.assert_allclose(x, feature, atol=1e-9)
            np.testing.assert_allclose(y, target, atol=1e-9)
            pred = x @ critic.coef
            np.testing.assert_allclose(pred, row["prediction"], atol=1e-9)
            examples.append((x, y))
            pairs.append(dict(step=step, **row))
        critic.fit(examples)
        np.testing.assert_allclose(
            critic.coef, json.loads((a.root / "critic.json").read_text()), atol=1e-9
        )
    print(
        "events",
        sum(int(r["events"]) for r in updates),
        "truncated",
        sum(int(r["truncated"]) for r in updates),
    )
    for role in train.ROLES:
        rows = [r for r in pairs if r["role"] == role]
        print(role, len(rows), sum(r["changed"] for r in rows))
    test = [r for r in pairs if r["step"] > 0]
    y = np.array([r["target"] for r in test])
    pred = np.array([r["prediction"] for r in test])
    study.write(
        root / "critic.csv",
        [
            {
                "head": k,
                "n": len(y),
                "mae": np.abs(pred[:, i] - y[:, i]).mean(),
                "zero": np.abs(y[:, i]).mean(),
            }
            for i, k in enumerate(train.prev.old.HEADS)
        ],
    )


def replay():
    """One-step ablation on exactly the visited state, not an alternative rollout."""
    rows = []
    base = validation.final()
    for panel, folder, pattern, count in [
        ("validation", study.sim.ROOT / "validation/v26", "*_v26.json", 4),
        ("stress", root / "stress/v26", "*_v26.json", 3),
        ("external", root / "external_test/external", "*_V26.json", 6),
    ]:
        paths = sorted(folder.glob("**/results/" + pattern))
        if len(paths) != count:
            raise ValueError("missing replay streams")
        for path in paths:
            pools = study.sim.old.audit.rr.grid.policy_stats_by_pool(
                json.loads(path.read_text())
            )
            for role in train.ROLES:
                model = base[role]
                weight = model["attention"]["out"][-1]
                for e in pools[role + "-0"]["phase_gate"]["trajectory"]:
                    if panel != "external" and not e["window"]:
                        continue
                    local = dict(
                        model,
                        attention=dict(model["attention"], out=[0.0] * 16 + [weight]),
                    )
                    if role == "prefill":
                        local["budget"] = e["available"]
                    alt = train.rank.decision(
                        e["x"], e["free"], {"model": local}, None
                    )["selected"]
                    rows.append(
                        {
                            "panel": panel,
                            "stream": path.stem,
                            "role": role,
                            "window": e["window"],
                            "time": e["t"],
                            "order_changed": int(e["selected"] != alt),
                            "set_changed": int(set(e["selected"]) != set(alt)),
                        }
                    )
    study.write(root / "interaction.csv", rows)


def summarize():
    rows = []
    for name, count in (("validation", 8), ("stress", 6)):
        data = read(root / (name + ".csv"))
        if name == "validation":
            data += read(root / "plain_validation.csv")
            data += read(root / "direct_validation.csv")
        for method in dict.fromkeys(r["method"] for r in data):
            group = [r for r in data if r["method"] == method]
            if (
                len(group) != count
                or len({(r["client"], r["window"]) for r in group}) != count
            ):
                raise ValueError("incomplete panel")
            rows.append(old.summarize(group, method, name))
    files = list((root / "external_test" / "external").glob("**/results/*_V26.json"))
    if len(files) != 6:
        raise ValueError("incomplete external test")
    for path in files:
        pools = study.sim.old.audit.rr.grid.policy_stats_by_pool(
            json.loads(path.read_text())
        )
        for role in train.ROLES:
            ev = pools[role + "-0"]["phase_gate"]["trajectory"]
            validation.audit_history([dict(e, role=role) for e in ev])
    baseline = {}
    for label, folder in (("V25", study.parent.ROOT), ("V26", root)):
        data = read(folder / "external_test/external.csv")
        if len(data) != 6:
            raise ValueError("missing external test")
        for row in data:
            key = tuple(
                row[k] for k in ("source", "load", "slice", "queues", "scale", "n")
            )
            ref = [
                float(row[k if k == "out_tps" else k + "_ms"])
                / (1 + float(row[k + "_pct"]) / 100)
                for k in old.metrics
            ]
            if label == "V25":
                baseline[key] = ref
            else:
                np.testing.assert_allclose(baseline.pop(key), ref, atol=1e-8, rtol=1e-9)
        rows.append(old.summarize(data, label, "external"))
    if baseline:
        raise ValueError("trace mismatch")
    study.write(root / "summary.csv", rows)


if __name__ == "__main__":
    audit_training()
    replay()
    summarize()
