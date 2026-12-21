"""Paired one-swap interventions on top of native UniBoost in both pools."""

import argparse
import json

import map_servegen_v19 as prev

old, exp, audit = prev.run, prev.exp, prev.audit
ROOT = old.ROOT.with_name("servegen_v20")
PROBES = {"keep": -1, "first": 0, "second": 1, "third": 2}
SPLITS = ("teacher", "holdout", "fresh", "new")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SPLITS, default="teacher")
    p.add_argument("--methods", default=",".join(PROBES))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--clients", default="")
    a = p.parse_args()
    a.root = ROOT / a.split
    a.source = exp.cal.ROOT
    a.reference = argparse.Namespace(
        split=a.split, source=a.source, root=old.ROOT / a.split
    )
    return a


def data(a):
    cases = old.cases(a.reference)
    for name in ("streams.json", "profiles.json"):
        exp.cal.pin(a.root / name, json.loads((a.reference.root / name).read_text()))
    return cases


def stream(a, c, w, m):
    ds = f"sg_swap_{c}"
    exp.sg.require_training_source(ds)
    _, rows, spec = old.study.stream(a, c, w, "US")
    cfg = {"limit": 3}
    if m in PROBES:
        cfg["probe"] = PROBES[m]
    elif m == "live" and a.split != "teacher":
        import train_servegen_v20 as train

        cfg.update(
            model=train.load(),
            profile=json.loads((a.root / "profiles.json").read_text())[str(c)],
        )
    else:
        raise ValueError("invalid D policy")
    spec["phase_gate"].update(decode_event=cfg, audit_forecasts=False)
    return ds, rows, spec


def launch(a):
    work = [
        (c, w, m)
        for c, w in data(a).items()
        if not a.clients or str(c) in a.clients.split(",")
        for m in a.methods.split(",")
    ]
    if not work:
        raise ValueError("no jobs")
    old.study.previous.prev.v15.launch(a, work, stream)


if __name__ == "__main__":
    launch(options())
