"""First live V16 proposal, accept or veto it and signal D after the P dispatch."""

import argparse
import json

import map_servegen_v18 as prev

study, exp = prev.study, prev.exp
ROOT = study.ROOT.with_name("servegen_v19")
ARMS = ("S", "R", "PS", "PR")
SPLITS = ("teacher", "validation", "holdout", "fresh", "new")
NEW = (("m-mid", 42, 560400), ("m-large", 20, 1077600), ("m-large", 69, 72000))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SPLITS, default="teacher")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--methods", default=",".join(ARMS))
    p.add_argument("--clients", default="")
    a = p.parse_args()
    a.root = ROOT / a.split
    a.source = exp.cal.ROOT
    return a


def cases(a):
    if a.split == "new":
        return study.data(
            argparse.Namespace(root=a.root, source=a.source, split="fresh"), fresh=NEW
        )
    data = study.data(
        argparse.Namespace(root=study.ROOT / a.split, source=a.source, split=a.split)
    )
    for name in ("pg.json", "profiles.json", "streams.json"):
        exp.cal.pin(
            a.root / name, json.loads((study.ROOT / a.split / name).read_text())
        )
    return data


def stream(a, c, w, m):
    ds = f"sg_event_{c}"
    exp.sg.require_training_source(ds)
    if m in ("UB", "SA", "pg") and a.split == "new":
        _, rows, cfg = study.stream(a, c, w, m)
        return ds, rows, cfg
    _, rows, cfg = study.stream(a, c, w, "pgSS")
    if m in ARMS:
        action = {"arm": m}
    elif m == "joint" and a.split != "teacher":
        import train_servegen_v19 as learn

        action = {"router": learn.load()}
    else:
        raise ValueError("unexpected event arm")
    cfg["phase_gate"]["joint_event"] = action
    return ds, rows, cfg


def launch(a):
    data = cases(a)
    methods = a.methods.split(",")
    work = [
        (c, w, m)
        for c, w in data.items()
        if not a.clients or str(c) in a.clients.split(",")
        for m in methods
    ]
    if not work or len(set(methods)) != len(methods):
        raise ValueError("invalid launch")
    study.previous.prev.v15.launch(a, work, stream)


if __name__ == "__main__":
    launch(options())
