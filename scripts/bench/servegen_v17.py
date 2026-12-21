"""Native multi-bin ServeGen comparison. Factor P admission and D ordering."""

import json
from pathlib import Path

import servegen_v16 as prev

exp, old = prev.exp, prev.old
ROOT = prev.teacher.ROOT.with_name("servegen_v17")
NEW = (
    ("m-small", 22, 1183200),
    ("m-mid", 59, 608400),
    ("m-large", 35, 474000),
    ("m-mid", 26, 238800),
)
METHODS = ("UB", "SA", "SS", "pg", "pgSS", "risk", "committee")


def options():
    a = exp.options()
    if a.root == exp.ROOT:
        a.root = ROOT
    if a.methods == ",".join((*exp.METHODS, "U0")):
        a.methods = ",".join(METHODS)
    return a


def customers(a):
    exp.old.sim.lock(a.source)
    used = {
        tuple(r[:2])
        for sets in (exp.cal.manifest(), exp.sg.WINDOWS, exp.entries())
        for group in sets.values()
        for r in group
    }
    used.update(r[:2] for r in prev.NEW + old.live.FRESH)
    used.update(("m-large", c) for c, _ in prev.v15.NEW)
    for v in (8, 9):
        rows = json.loads(
            Path(__file__).with_name(f"servegen_windows_v{v}.json").read_text()
        )
        for group in rows.values() if isinstance(rows, dict) else [rows]:
            used.update((r[0], r[1]) for r in group)
    if any((m, c) in used for m, c, _ in NEW) or len({c for _, c, _ in NEW}) != len(
        NEW
    ):
        raise ValueError("overlapping ServeGen model/client")
    data = {c: exp.stream("holdout", m, c, ts) for m, c, ts in NEW}
    exp.cal.pin(a.root / "streams.json", data)
    profiles = {c: old.old.profile(old.old.gauss.history(w)) for c, w in data.items()}
    exp.cal.pin(a.root / "profiles.json", profiles)
    pg = json.loads((prev.teacher.ROOT / "pg.json").read_text())
    if pg["training"] != exp.sg.sha(prev.teacher.ROOT / "training.json"):
        raise ValueError("invalid V16")
    exp.cal.pin(a.root / "pg.json", pg)
    return data


def stream(a, c, w, method):
    ds = f"sg_factor_{c}"
    exp.sg.require_training_source(ds)
    if method not in METHODS:
        raise ValueError(method)
    spec = exp.config(
        a,
        {"pg": "SA", "pgSS": "SS", "risk": "SA", "committee": "SA"}.get(method, method),
    )
    if method in ("pg", "pgSS", "risk", "committee"):
        filename = "pg.json" if method in ("pg", "pgSS") else method + ".json"
        cfg = {
            "profile": json.loads((a.root / "profiles.json").read_text())[str(c)],
            "model": json.loads((a.root / filename).read_text()),
        }
        spec["phase_gate"].update(release_feedback=True, subset_actor={"wait": cfg})
    return ds, w["rows"], spec


def run(a):
    work = [
        (c, w, m)
        for c, w in customers(a).items()
        for m in a.methods.split(",")
        if not a.clients or str(c) in a.clients.split(",")
    ]
    prev.v15.launch(a, work, stream)


if __name__ == "__main__":
    run(options())
