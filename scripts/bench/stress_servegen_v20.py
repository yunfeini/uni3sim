"""Longer renewal input with one shared 24-request warm prefix. No stitching."""

import numpy as np
import train_servegen_v20 as learn

run = learn.table.run
exp = run.exp
ROOT = run.ROOT / "pressure"
CLIENT = 158
COUNT = 512
PREFIX = 24


def data(a):
    w = exp.prepare(a)[CLIENT]
    from servegen import construct

    if w["split"] != "validation":
        raise ValueError("pressure uses validation only")
    rng = np.random.RandomState(20500158)
    source, _ = exp.sg.window(w["model"], CLIENT, w["timestamp"])
    pairs = construct._sample_data_batch(source, COUNT + PREFIX, rng)
    gaps = construct._sample_iats(source, COUNT / source.window_size, rng)
    t = np.cumsum(gaps)
    t = (t - t[0]) * COUNT / source.window_size
    profile = run.old.study.previous.old.old.profile(
        run.old.study.previous.old.old.gauss.history(w)
    )
    groups = {}
    for label, scale in (("low", 0.8), ("high", 1.4)):
        times = np.r_[
            np.arange(PREFIX) * 10, PREFIX * 10 + t * w["mean_y"] / (750 * scale)
        ]
        rows = [
            {
                "request_id": f"sg_press_{i}",
                "arrival_s": round(float(now), 6),
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
            }
            for i, (now, r) in enumerate(zip(times, pairs, strict=True))
        ]
        groups[label] = dict(w, rows=rows, profile=profile)
    exp.cal.pin(ROOT / "pressure.json", groups)
    return groups


def stream(a, c, w, m):
    ds = f"sg_press_{c}"
    exp.sg.require_training_source(ds)
    _, rows, spec = run.old.study.stream(a, CLIENT, w, "UB" if m == "UB" else "US")
    if m in ("live", "renew"):
        spec["phase_gate"].update(
            audit_forecasts=False,
            decode_event={"model": learn.load(), "profile": w["profile"], "limit": 3},
        )
        if m == "renew":
            spec["phase_gate"]["decode_event"]["refresh"] = 12
    elif m != "UB":
        raise ValueError(m)
    return ds, rows, spec


def simulate(a):
    a.root = ROOT
    a.source = exp.cal.ROOT
    cases = data(a)
    work = [(c, w, m) for c, w in cases.items() for m in a.methods.split(",")]
    run.old.study.previous.prev.v15.launch(a, work, stream)
    if set(a.methods.split(",")) == {"UB"}:
        return
    rows = []
    for c, w in cases.items():
        for m in dict.fromkeys(["UB", *a.methods.split(",")]):
            ds, requests, spec = stream(a, c, w, m)
            groups, pools, sig = run.audit.read(
                ROOT / m, ds, m, requests, spec, continuous=True
            )
            run.audit.gamma_rows(CLIENT, "UB", pools, continuous=True)
            g = groups[0][PREFIX:]
            if (
                len(g) != COUNT
                or max(p["finish"] for p in groups[0][:PREFIX]) >= g[0]["arrival"]
            ):
                raise ValueError("invalid renewal scoring")
            score = run.audit.score([g])
            swaps = events = 0
            if m == "UB":
                base = score
                signature = sig
            else:
                if signature != sig:
                    raise ValueError("input drift")
                d = pools["decode-0"]["phase_gate"]
                learn.table.events(d, spec["phase_gate"]["decode_event"])
                swaps = d["reorders"]
                events = d["events"]
            rows.append(
                dict(
                    client=CLIENT,
                    level=c,
                    method=m,
                    events=events,
                    swaps=swaps,
                    arrivals_s=g[-1]["arrival"] - g[0]["arrival"],
                    peak=max(
                        sum(q["arrival"] <= p["arrival"] < q["finish"] for q in g)
                        for p in g
                    ),
                    **score,
                    **run.prev.effect(score, base),
                )
            )
    exp.cal.write(
        ROOT / ("renew.csv" if "renew" in a.methods.split(",") else "results.csv"), rows
    )


if __name__ == "__main__":
    simulate(run.options())
