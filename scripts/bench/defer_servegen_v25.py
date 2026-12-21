"""Exploratory inference ablation. Freeze both networks and reuse final tail price."""

import csv

import validate_servegen_v25 as validation

from src.serving.schedule.policy import neural_rank

sim = validation.sim


def model():
    result = validation.final()
    with (sim.ROOT / "updates.csv").open() as f:
        updates = list(csv.DictReader(f))
    result["prefill"]["defer_price"] = float(updates[-1]["next_p99"])
    return result


def check(events, skips):
    for e in events:
        ids = e["candidates"]
        if [r[-1] for r in e["x"]] != [skips.get(k, 0) for k in ids]:
            raise ValueError("history mismatch")
        neural_rank.update_skips(skips, ids, e["selected"])


def run():
    a, data = sim.run(-1, {"v25_defer": model()})
    rows = []
    for row, _, _, events in sim.prev.episodes(a, data, "v25_defer", False):
        check([e for e in events if e["role"] == "prefill"], {})
        if row["window"]:
            rows.append(row)
    sim.write(sim.ROOT / "defer.csv", rows)


def external():
    from types import SimpleNamespace

    import external_servegen_v20 as harness

    frozen = model()
    folder = sim.ROOT / "external_defer"
    sim.pin(folder / "actor.json", frozen)
    harness.run(
        harness.ref.train.options(),
        SimpleNamespace(root=folder, load=lambda: frozen),
        "V25b",
        "renew",
    )


if __name__ == "__main__":
    import sys

    if "--workers" in sys.argv:
        external()
    else:
        run()
