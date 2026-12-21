"""Handoff feedback on V20, native paired intervention streams."""

import argparse
import json

import numpy as np
import stress_servegen_v20 as previous

run, exp = previous.run, previous.exp
ROOT = run.ROOT.with_name("servegen_v21")
CLIENTS = {"teacher": (7, 31, 58, 129), "validation": (11, 86)}
MENU = ("UB", "renew", "clear", "cap", "veto")
PERIOD = 10
N = 36
WINDOWS = 8
SCALES = {"low": 0.8, "high": 1.4}


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=(*CLIENTS, "pressure"), default="teacher")
    p.add_argument("--methods", default=",".join(MENU))
    p.add_argument("--clients", default="")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.root = ROOT / a.split
    a.source = exp.cal.ROOT
    return a


def sample(w):
    from servegen import construct

    source, _ = exp.sg.window(w["model"], w["client"], w["timestamp"])
    rng = np.random.RandomState(21000000 + w["client"])
    levels = []
    rows = []
    for j in range(WINDOWS):
        if j % 2 == 0:
            levels.extend(rng.permutation(["low", "high"]).tolist())
        pairs = construct._sample_data_batch(source, N, rng)
        dt = np.cumsum(construct._sample_iats(source, N / source.window_size, rng))
        times = (
            (dt - dt[0])
            * N
            / source.window_size
            * w["mean_y"]
            / (750 * SCALES[levels[j]])
        )
        for i, (p, t) in enumerate(zip(pairs, times, strict=True)):
            rows.append(
                {
                    "request_id": f"sg_kv_{w['client']}_{j}_{i}",
                    "arrival_s": round(float(j * PERIOD + t), 6),
                    "input_tokens": int(p["input_tokens"]),
                    "output_tokens": int(p["output_tokens"]),
                }
            )
    profile = run.old.study.previous.old.old.profile(
        run.old.study.previous.old.old.gauss.history(w)
    )
    return dict(w, levels=levels, rows=rows, profile=profile)


def data(a):
    if a.split == "pressure":
        cases = json.loads((previous.ROOT / "pressure.json").read_text())
    else:
        source = exp.prepare(a)
        cases = {c: sample(source[c]) for c in CLIENTS[a.split]}
        if any(w["split"] != a.split for w in cases.values()):
            raise ValueError("cross-split contamination")
    exp.cal.pin(a.root / "inputs.json", cases)
    return cases


def stream(a, c, w, m):
    ds = f"sg_feedback_{c}"
    exp.sg.require_training_source(ds)
    _, rows, spec = run.old.study.stream(a, w["client"], w, "UB" if m == "UB" else "US")
    if m != "UB":
        cfg = {
            "model": previous.learn.load(),
            "profile": w["profile"],
            "limit": 3,
            "refresh": 12,
            "handoff": m,
        }
        if m == "actor":
            import train_servegen_v21 as fit

            cfg.update(model=fit.load(), handoff="renew")
        spec["phase_gate"].update(audit_forecasts=False, decode_event=cfg)
    return ds, rows, spec


def launch(a):
    cases = data(a)
    # The short native branches need only seven parameter updates. A private
    # method tag avoids V12's additional 23-window check on its UB runs.
    jobs = [
        (c, w, "base" if m == "UB" else m)
        for c, w in cases.items()
        if not a.clients or str(c) in a.clients.split(",")
        for m in a.methods.split(",")
    ]
    if not jobs:
        raise ValueError("empty launch")
    run.old.study.previous.prev.v15.launch(
        a, jobs, lambda a, c, w, m: stream(a, c, w, "UB" if m == "base" else m)
    )


if __name__ == "__main__":
    launch(options())
