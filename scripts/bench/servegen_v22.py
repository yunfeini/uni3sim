"""Native V22 verification on drained cohorts and an unbroken multi-window stream."""

import argparse
import json

import numpy as np
import report_servegen_v21 as old

fit, sim = old.fit, old.sim
root = fit.root.with_name("servegen_v22")
exp = fit.exp
SPLITS = ("long", "validation", "pressure", "unseen")
UNSEEN = (("m-large", 13, 720000), ("m-mid", 29, 210600))
PREFIX = 24
COUNT = 2200


def data(a):
    if a.split == "unseen":
        import servegen_v18 as past
        import servegen_v19 as newer

        if {r[:2] for r in UNSEEN} & {r[:2] for r in newer.NEW}:
            raise ValueError("reused V19 customer")
        cases = past.data(
            argparse.Namespace(root=a.root, source=a.source, split="fresh"),
            fresh=UNSEEN,
        )
        results = {c: sim.sample(w) for c, w in cases.items()}
        exp.cal.pin(a.root / "inputs.json", results)
        return results
    if a.split != "long":
        return old.load(a.split)[1]
    w = exp.prepare(a)[158]
    if w["split"] != "validation":
        raise ValueError("teacher in long test")
    from servegen import construct

    source, _ = exp.sg.window(w["model"], 158, w["timestamp"])
    rng = np.random.RandomState(22000158)
    pairs = construct._sample_data_batch(source, COUNT + PREFIX, rng)
    gaps = construct._sample_iats(source, COUNT / source.window_size, rng)
    t = np.cumsum(gaps)
    arrival = np.r_[
        np.arange(PREFIX) * 10,
        PREFIX * 10 + (t - t[0]) * COUNT / source.window_size * w["mean_y"] / 1000,
    ]
    rows = [
        {
            "request_id": f"sg_long22_{i}",
            "arrival_s": round(float(now), 6),
            "input_tokens": int(pair["input_tokens"]),
            "output_tokens": int(pair["output_tokens"]),
        }
        for i, (now, pair) in enumerate(zip(arrival, pairs, strict=True))
    ]
    if rows[-1]["arrival_s"] < 260:
        raise ValueError("insufficient continuous span")
    prior = json.loads((fit.root / "pressure" / "inputs.json").read_text())["high"][
        "profile"
    ]
    result = {"long": dict(w, rows=rows, profile=prior)}
    exp.cal.pin(a.root / "inputs.json", result)
    return result


def stream(a, c, w, m):
    if m in ("clear", "cap", "veto"):
        return sim.stream(a, c, w, m)
    if m in ("UB", "V20", "V21"):
        return sim.stream(a, c, w, {"UB": "UB", "V20": "renew", "V21": "actor"}[m])
    import train_servegen_v22 as train

    ds, rows, spec = sim.stream(a, c, w, "renew")
    cfg = spec["phase_gate"]["decode_event"]
    cfg.update(
        profile=train.shared(),
        model={
            "V22": train.load,
            "Roll": train.rolling_model,
            "V22b": train.expanded_model,
        }[m](),
    )
    return ds, rows, spec


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=(*SPLITS, "teacher"), default="long")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--methods", default="V22")
    a = p.parse_args()
    a.root = root / a.split
    a.source = exp.cal.ROOT
    return a


if __name__ == "__main__":
    a = options()
    cases = data(a)
    print(
        [(c, len(w["rows"]), w["rows"][-1]["arrival_s"]) for c, w in cases.items()],
        flush=True,
    )
    jobs = [(c, w, m) for c, w in cases.items() for m in a.methods.split(",")]
    updates = {"long": PREFIX + 2, "pressure": PREFIX}.get(a.split, sim.WINDOWS - 1)
    sim.run.old.study.previous.prev.v15.launch(a, jobs, stream, min_updates=updates)
