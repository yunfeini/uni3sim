"""Evaluate one frozen deterministic V23 model on all six warmed trace cells."""

import json
import os
from types import SimpleNamespace

import external_servegen_v20 as harness
import servegen_v23 as sim


def external(a, name):
    if name not in ("warm", "scratch", "bc"):
        raise ValueError(name)
    folder = sim.ROOT / "validation" / name
    model = json.loads((folder / "actor.json").read_text())
    if model["kind"] != "neural_rank":
        raise ValueError("wrong neural checkpoint")
    harness.run(a, SimpleNamespace(root=folder, load=lambda: model), name, "renew")


if __name__ == "__main__":
    external(harness.ref.train.options(), os.environ.get("V23_METHOD", "warm"))
