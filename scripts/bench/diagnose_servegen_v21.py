"""Explain V21 scores only on reached events. No fitting or alternative rollouts."""

import csv
import json

import external_servegen_v20 as harness
import numpy as np
import train_servegen_v21 as fit


def score(e, model, profile):
    o = e["obs"]
    x = fit.actor.features(o, profile, model["context"])
    z = fit.actor.encode(x, model["mu"], model["sd"])
    if model["context"] != "distribution" or len(z) != 28:
        raise ValueError("feature layout changed")
    parts = z * np.array(model["weights"])
    costs = model["penalty"] * np.maximum(0, z @ np.asarray(model["risk_heads"]))
    raw = parts.sum() - model["margin"]
    net = raw - costs.sum()
    if (net > 0) != bool(e["action"]):
        raise ValueError("policy mismatch")
    return {
        "window": e["window"],
        "now": e["t"],
        "backlog": o["kv"]["pending"],
        "intercept": parts[0] - model["margin"],
        "pair": parts[1:6].sum(),
        "handoff": parts[6:18].sum(),
        "distribution": parts[18:].sum(),
        "kv_cost": costs[0],
        "tail_cost": costs[1],
        "tps_cost": costs[2],
        "raw": raw,
        "net": net,
        "removed": int(raw > 0 >= net),
        "swaps": e["action"],
    }


def run():
    root = fit.root
    model = fit.load()
    ref = harness.ref.root / "external_profile.json"
    lock = json.loads((root / "external_lock.json").read_text())
    if lock["profile"] != fit.exp.sg.sha(ref) or lock["model"] != fit.exp.sg.sha(
        root / "actor.json"
    ):
        raise ValueError("external drift")
    output = []
    for split in ("validation", "pressure", "external"):
        folder = root / split
        if split != "external":
            data = json.loads((folder / "inputs.json").read_text())
            folder = folder / "actor" / "pd_disagg"
        with (
            (root / "external.csv")
            if split == "external"
            else (root / split / "cells.csv")
        ).open() as f:
            cells = [r for r in csv.DictReader(f) if r["method"] in ("V21", "actor")]
        for r in cells:
            if split == "external":
                level = r["load"]
                source = r["source"]
                ds = source + "_" + level
                profile = json.loads(ref.read_text())
                name = "V21"
            else:
                level = r["level"]
                source = split + " " + r["client"]
                key = r["client"] if split == "validation" else level
                ds = "sg_feedback_" + key
                profile = data[key]["profile"]
                name = "actor"
            raw = json.loads(
                (folder / ds / "results" / f"{ds}_s1_{name}.json").read_text()
            )
            gate = fit.exp.rr.grid.policy_stats_by_pool(raw)["decode-0"]["phase_gate"]
            records = [
                dict(source=source, level=level, **score(e, model, profile))
                for e in gate["trajectory"]
                if split != "validation" or data[key]["levels"][e["window"]] == level
            ]
            if len(records) != int(r["events"]) or sum(
                v["swaps"] for v in records
            ) != int(r["swaps"]):
                raise ValueError("missing events")
            print(
                source,
                level,
                len(records),
                sum(v["swaps"] for v in records),
                sum(v["removed"] for v in records),
            )
            output.extend(records)
    fit.exp.cal.write(root / "scores.csv", output)


if __name__ == "__main__":
    run()
