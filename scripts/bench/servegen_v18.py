"""Matched joint action maps on drained, long-lived native PD streams."""

import argparse
import json
from pathlib import Path

import servegen_v17 as previous

exp = previous.exp
ROOT = previous.ROOT.with_name("servegen_v18")
TEACHER = (7, 31, 53, 58, 119, 129)
SPLITS = ("teacher", "validation", "holdout", "fresh")
FRESH = (("m-small", 27, 409800), ("m-mid", 76, 148200), ("m-large", 28, 672600))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SPLITS, default="teacher")
    p.add_argument("--methods", default="pg,pgSS")
    p.add_argument("--clients", default="")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    a.source = exp.cal.ROOT
    a.root = ROOT / a.split
    return a


def data(a, fresh=FRESH):
    exp.old.sim.lock(a.source)
    if a.split == "teacher":
        cases = exp.prepare(argparse.Namespace(source=a.source, root=exp.ROOT))
        cases = {
            c: w for c, w in cases.items() if c in TEACHER and w["split"] == "teacher"
        }
        if set(cases) != set(TEACHER):
            raise ValueError("unexpected teacher cohort")
    elif a.split == "validation":
        cases = previous.prev.data(
            argparse.Namespace(source=a.source, root=previous.prev.teacher.ROOT)
        )
    elif a.split == "fresh":
        used = {
            tuple(r[:2])
            for sets in (exp.cal.manifest(), exp.sg.WINDOWS, exp.entries())
            for group in sets.values()
            for r in group
        }
        used.update(
            r[:2] for r in previous.prev.NEW + previous.old.live.FRESH + previous.NEW
        )
        used.update(("m-large", c) for c, _ in previous.prev.v15.NEW)
        for v in (8, 9):
            rows = json.loads(
                Path(__file__).with_name(f"servegen_windows_v{v}.json").read_text()
            )
            for group in rows.values() if isinstance(rows, dict) else [rows]:
                used.update((r[0], r[1]) for r in group)
        if fresh != FRESH:
            used.update(r[:2] for r in FRESH)
        if any((m, c) in used for m, c, _ in fresh):
            raise ValueError("reused ServeGen client")
        cases = {c: exp.stream("holdout", m, c, t) for m, c, t in fresh}
    elif a.split == "holdout":
        cases = previous.customers(
            argparse.Namespace(source=a.source, root=previous.ROOT)
        )
    else:
        raise ValueError(a.split)
    exp.cal.pin(a.root / "streams.json", cases)
    profiles = {
        c: previous.old.old.profile(previous.old.old.gauss.history(w))
        for c, w in cases.items()
    }
    exp.cal.pin(a.root / "profiles.json", profiles)
    artifact = json.loads((previous.prev.teacher.ROOT / "pg.json").read_text())
    if artifact["training"] != exp.sg.sha(previous.prev.teacher.ROOT / "training.json"):
        raise ValueError("changed expert")
    exp.cal.pin(a.root / "pg.json", artifact)
    return cases


def stream(a, c, w, m):
    ds = f"sg_joint_{c}"
    exp.sg.require_training_source(ds)
    base = {"US": "AS", "UR": "AS", "pgR": "pgSS", "SR": "SS", "AR": "AS"}.get(m, m)
    if base in ("pg", "pgSS"):
        _, rows, spec = previous.stream(a, c, w, base)
    elif base in ("AA", "AS", "SA", "SS", "UB"):
        rows, spec = w["rows"], exp.config(a, base)
    else:
        raise ValueError(m)
    if m in ("US", "UR"):
        spec["phase_gate"]["prefill_uniboost"] = True
    if m.endswith("R"):
        spec["phase_gate"]["decode_min_probability"] = 0.60
    return ds, rows, spec


def launch(a):
    cases = data(a)
    work = [
        (c, w, m)
        for c, w in cases.items()
        if not a.clients or str(c) in a.clients.split(",")
        for m in a.methods.split(",")
    ]
    if not work:
        raise ValueError("no selected cohorts")
    previous.prev.v15.launch(a, work, stream)


if __name__ == "__main__":
    launch(options())
