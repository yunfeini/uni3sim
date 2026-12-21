"""Frozen V16 disaggregated and V10 colocated comparisons on paired streams."""

import json

import external_servegen_v10 as ext
import numpy as np
import servegen_v16 as run

rr, train, exp = ext.phase.rr, ext.train, run.exp
ROOT = run.teacher.ROOT / "comparison"
PD, CO = exp.PD, "colocated"
CURRENT = {PD: "V16-PG", CO: "V10-Joint"}
METHODS = ("fcfs", "sjf", "uniboost")


def freeze(a):
    train.lock(a)
    root = run.teacher.ROOT
    sha = exp.sg.sha
    model = json.loads((root / "pg.json").read_text())
    if model["training"] != sha(root / "training.json") or model["stage"] != "pg":
        raise ValueError("wrong V16 model")
    exp.cal.pin(
        ROOT / "frozen.json",
        {
            str(p.name): sha(p)
            for p in (
                a.root / "frozen.json",
                root / "training.json",
                root / "pg.json",
                a.source / "prior.json",
                root / "profiles.json",
                root / "streams.json",
            )
        },
    )
    return model


def external_spec(a):
    model = freeze(a)
    # No test calibration. Use one shared historical ServeGen prior for all sources.
    data = np.asarray(json.loads((a.source / "prior.json").read_text()))
    subset = data[np.linspace(0, len(data) - 1, 96).round().astype(int)]
    profile = run.old.old.profile(
        {
            name: run.old.old.gauss.encode(vals.reshape(8, 12))
            for name, vals in zip(("prefill", "decode"), subset.T, strict=True)
        }
    )
    exp.cal.pin(ROOT / "external_profile.json", profile)
    spec = exp.config(a, "SA")
    spec.pop("audit_pd_paths")
    spec["phase_gate"].update(
        release_feedback=True,
        subset_actor={"wait": {"profile": profile, "model": model}},
    )
    return spec


def external(a):
    spec = external_spec(a)
    for start in train.STARTS:
        blocks = ext.external(a, start)

        def provider(ds, level, offset, blocks=blocks):
            return blocks[ds], 1.0, None, rr.grid.LOAD_SCALES[ds][level]

        ext.phase.run_stage(
            ROOT,
            f"external_{start}",
            {CURRENT[PD]: None},
            a.workers,
            contexts=[r for r in ext.contexts(start) if r[1] == PD],
            configure=lambda *args: spec,
            data_provider=provider,
        )
    freeze(a)


if __name__ == "__main__":
    external(train.options())
