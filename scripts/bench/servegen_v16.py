"""New ServeGen customers for evaluating prefill wait costs in native PD."""

import json
from pathlib import Path

import teacher_servegen_v16 as teacher

v15, exp, old = teacher.v15, teacher.exp, teacher.old
NEW = (
    ("m-large", 124, 487800),
    ("m-large", 52, 666600),
    ("m-large", 143, 841200),
    ("m-mid", 63, 226200),
)
METHODS = ("SA", "UB", "v14", "release", "delay", "actor", "pg")


def data(a):
    exp.old.sim.lock(a.source)
    used = {int(c) for c in json.loads((v15.ROOT / "profiles.json").read_text())}
    for split in (exp.cal.manifest(), exp.sg.WINDOWS):
        used.update(r[1] for g in split.values() for r in g)
    for v in (8, 9):
        rows = json.loads(
            Path(__file__).with_name(f"servegen_windows_v{v}.json").read_text()
        )
        for g in rows.values() if isinstance(rows, dict) else [rows]:
            used.update(r[1] for r in g)
    if any(c in used for _, c, _ in NEW) or len({c for _, c, _ in NEW}) != len(NEW):
        raise ValueError("reused customer")
    result = {c: exp.stream("holdout", model, c, ts) for model, c, ts in NEW}
    exp.cal.pin(a.root / "streams.json", result)
    return result


def stream(a, c, w, method):
    _, rows, spec = v15.stream(a, c, w, method)
    ds = f"sg_delay_{c}"
    exp.sg.require_training_source(ds)
    return ds, rows, spec


def run(a):
    customers = data(a)
    profiles = {
        c: old.old.profile(old.old.gauss.history(w)) for c, w in customers.items()
    }
    exp.cal.pin(a.root / "profiles.json", profiles)
    exp.cal.pin(
        a.root / "release.json", json.loads((v15.ROOT / "release.json").read_text())
    )
    methods = a.methods.split(",")
    if "gated" in methods:
        gate = json.loads((a.root / "gate_pg.json").read_text())
        gate.update(
            kind="gated_v16",
            experts=[
                json.loads((old.t.ROOT / "teacher.json").read_text()),
                json.loads((a.root / "release.json").read_text()),
            ],
        )
        exp.cal.pin(a.root / "gated.json", gate)
    if not set(methods) <= {*METHODS, "gated"} or len(methods) != len(set(methods)):
        raise ValueError("specify --methods " + ",".join((*METHODS, "gated")))
    work = [
        (c, w, m)
        for c, w in customers.items()
        for m in methods
        if not a.clients or str(c) in a.clients.split(",")
    ]
    v15.launch(a, work, stream)


if __name__ == "__main__":
    run(teacher.options())
