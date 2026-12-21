"""Run the two frozen treatments with identical warm histories and traces."""

import json
from types import SimpleNamespace

import external_servegen_v20 as harness
import train_servegen_v22 as train


def rolling():
    model = json.loads((train.root / "rolling" / "actor.json").read_text())
    if model != train.rolling_model():
        raise ValueError("rolling baseline changed")
    return model


if __name__ == "__main__":
    a = harness.ref.train.options()
    harness.run(a, train, "V22", "renew")
    harness.run(
        a, SimpleNamespace(root=train.root / "rolling", load=rolling), "Roll", "renew"
    )
