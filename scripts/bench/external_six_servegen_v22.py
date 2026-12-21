"""Native external evaluation of the frozen six-option ablation."""

from types import SimpleNamespace

import external_servegen_v20 as harness
import train_servegen_v22 as train

if __name__ == "__main__":
    root = train.root / "extended"
    train.exp.cal.pin(root / "actor.json", train.expanded_model())
    harness.run(
        harness.ref.train.options(),
        SimpleNamespace(root=root, load=train.expanded_model),
        "V22b",
        "renew",
    )
