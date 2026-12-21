"""Post-freeze external evaluation. Never construct priors from test requests."""

import run_phase_study as phase
import servegen_calibration as cal
import servegen_data as sg
import train_servegen_v10 as train

METHODS = ("joint", "risk", "v19", "plain")


def external(a, start):
    train.lock(a)
    if start not in train.STARTS:
        raise ValueError("not a fixed external slice")
    files = {
        ds: phase.rr.BENCH / "full_source_traces" / f"{ds}.csv" for ds in phase.SOURCES
    }
    blocks = {}
    for ds, path in files.items():
        rows, _ = phase.rr.grid._load_full_trace(path, 4096, 8192)
        block = rows[start : start + phase.BLOCK]
        if len(block) != phase.BLOCK:
            raise ValueError("short external trace")
        blocks[ds] = block
    cal.pin(
        a.root / f"external_{start}.json",
        {
            "start": start,
            "frozen": sg.sha(a.root / "frozen.json"),
            "inputs": {ds: sg.sha(p) for ds, p in files.items()},
            "v19": {
                f: sg.sha(phase.rr.ACTOR / f)
                for f in ("actor.npz", "actor_sidecar.json")
            },
            "methods": METHODS,
            "scales": {ds: phase.rr.grid.LOAD_SCALES[ds] for ds in files},
        },
    )
    return blocks


def contexts(start):
    return [
        (ds, sc, q, level, start)
        for q in (1, 2)
        for level in ("high", "low")
        for ds in ("azure_full", "burstgpt2_full", "burstgpt3_full")
        for sc in phase.rr.grid.DEFAULT_SCENARIOS
    ]


def run(a, start):
    blocks = external(a, start)

    def provider(ds, level, offset):
        return (
            blocks[ds],
            1.0,
            a.source / "prior.json",
            phase.rr.grid.LOAD_SCALES[ds][level],
        )

    def configure(name, param, prior, ds, rows, offset, scenario):
        if name == "v19":
            return phase.config(name, prior)
        return train.config(a, scenario, name)

    phase.run_stage(
        a.root,
        f"external_{start}",
        dict.fromkeys(METHODS),
        a.workers,
        contexts=contexts(start),
        configure=configure,
        data_provider=provider,
    )
    train.lock(a)


if __name__ == "__main__":
    args = train.options()
    for offset in train.STARTS:
        run(args, offset)
