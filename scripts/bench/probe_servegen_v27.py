"""Additional one-action controls using only V26 training streams."""

import json
from copy import deepcopy

import numpy as np
import servegen_v27 as study
import train_servegen_v26 as old


def select(events, role):
    local = [e for e in events if e["role"] == role]
    # Select by position and pre-action queue size. Never inspect reward.
    result = []
    for pos in (0.5, 0.85):
        indexes = [i for i in range(1, len(local)) if i not in result]
        if not indexes:
            break

        def loss(i, pos=pos, local=local):
            e = local[i]
            return abs(i / (len(local) - 1) - pos) - 0.04 * np.log1p(
                len(e["candidates"]) - e["free"]
            )

        result.append(min(indexes, key=loss))
    return result


def run(step, critic):
    a, data = study.prev.grid(step, 8)
    src = json.loads((a.root / "live/actor.json").read_text())
    groups = list(study.sim.episodes(a, data, "live", True))
    jobs = []
    meta = {}
    original = json.loads((a.root / "paired.json").read_text())
    for r in original:
        c, role = r["client"], r["role"]
        main = next(g for g in groups if g[0]["client"] == c and g[0]["window"] == 2)
        for level, i in enumerate(select(main[-1], role)):
            m = f"probe27_{c}_{role}_{level}"
            variant = deepcopy(src)
            variant[role].update(control_window=2, control_ordinal=i)
            study.pin(a.root / m / "actor.json", variant)
            jobs.append((c, dict(data[c], explore=True), m))
            meta[m] = (c, role, i, main, level)
    study.sim.old.launch(a, jobs, study.sim.stream, min_updates=2)
    records = []
    for name, (c, role, i, main, level) in meta.items():
        pairs = list(study.sim.episodes(a, {c: data[c]}, name, True))
        for alt in pairs[:2]:
            g = next(
                g
                for g in groups
                if g[0]["client"] == c and g[0]["window"] == alt[0]["window"]
            )
            if g[1:] != alt[1:]:
                raise ValueError("history drift")
        idx, f, target = old.intervention(main, pairs[-1], role, i)
        records.append(
            {
                "client": c,
                "role": role,
                "ordinal": i,
                "stratum": ("middle", "late")[level],
                "event": idx,
                "features": f.tolist(),
                "target": target.tolist(),
            }
        )
    combined = []
    samples = []
    for r in original + records:
        x, y = np.asarray(r["features"]), np.asarray(r["target"])
        combined.append(
            {
                "step": step,
                "role": r["role"],
                "client": r["client"],
                "stratum": r.get("stratum", "first"),
                "ordinal": r.get("ordinal", 0),
                "target": y.tolist(),
                "prediction": (x @ critic.coef).tolist(),
            }
        )
        samples.append((x, y))
    critic.fit(samples)
    return combined


if __name__ == "__main__":
    critic = old.CounterfactualCritic()
    all_rows = []
    for step in range(study.prev.STEPS):
        all_rows.extend(run(step, critic))
        study.pin(study.ROOT / f"probes_{step}.json", all_rows)
        print("paired", len(all_rows), flush=True)
