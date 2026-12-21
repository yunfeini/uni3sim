"""Evaluate frozen policies only, with the same native harness on a second slice."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import external_servegen_v20 as harness
import servegen_v27 as study

OFFSET = 1800
root = study.ROOT / "fresh"
ref = harness.ref


def jobs(a):
    blocks = {}
    ids = {}
    for ds in ("azure_full", "burstgpt2_full", "burstgpt3_full"):
        source = ref.rr.BENCH / "full_source_traces" / f"{ds}.csv"
        rows, _ = ref.rr.grid._load_full_trace(source, 4096, 8192)
        blocks[ds] = rows[OFFSET : OFFSET + 24]
        current = {r["request_id"] for r in rows[OFFSET - 12 : OFFSET + 24]}
        if len(current) != 36 or current.intersection(
            r["request_id"] for r in rows[1488:1524]
        ):
            raise ValueError("invalid fresh slice")
        ids[ds] = {"source": ref.exp.sg.sha(source), "requests": sorted(current)}
    study.pin(root / "test_inputs.json", ids)
    tasks = [
        e
        for e in ref.warm.jobs(a, offset=OFFSET, root=root, blocks=blocks)
        if e[0][2] == "uniboost"
    ]
    if len(tasks) != 6:
        raise ValueError("incomplete test")
    for e in tasks:
        e[-1][0].timeout_s = 3600
    return tasks


def compare(a, name, model, *, output=root):
    folder = output / name
    study.pin(folder / "actor.json", model)
    profile = ref.study.external_spec(a)["phase_gate"]["subset_actor"]["wait"][
        "profile"
    ]
    tasks = jobs(a)

    def one(e):
        if name == "V25":
            ref.rr.run_lane(*e[-1])
        return harness.measure(e, profile, model, folder, name, "renew", offset=OFFSET)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(one, tasks))
    ref.exp.cal.write(folder / "external.csv", rows)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    a = ref.train.options()
    if mode == "baseline":
        compare(a, "V25", study.prev.start())
    elif mode in ("fresh", "old"):
        m = json.loads((study.ROOT / "final.json").read_text())
        if mode == "fresh":
            compare(a, "V27", m)
        else:
            folder = study.ROOT / "old"
            study.pin(folder / "actor.json", m)
            harness.run(a, SimpleNamespace(root=folder, load=lambda: m), "V27", "renew")
    else:
        raise ValueError(mode)
