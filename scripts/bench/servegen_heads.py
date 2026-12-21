"""Matched single vs per-deployment actor heads, using the frozen V5 teacher."""

import argparse
from copy import deepcopy
from pathlib import Path

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
import servegen_data as sg
import torch
import train_cross as tc
import train_phase_gate as train
import train_servegen_v5 as v5
from phase_gate import CROSS_FEATURES
from servegen_handoff import ROOT
from torch import nn

HEADS = ("split_plain", "split_bc", "split_ppo")


class SeparateHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(len(CROSS_FEATURES), 16), nn.Tanh(), nn.Linear(16, 8), nn.Tanh()
        )
        self.prefill = nn.Linear(8, 2)
        self.colocated = deepcopy(self.prefill)

    def forward(self, x):
        z = self.trunk(x)
        return torch.where(x[:, 2:3].bool(), self.colocated(z), self.prefill(z))

    def branch(self, scenario):
        return nn.Sequential(
            *self.trunk, self.prefill if scenario == sim.PD else self.colocated
        )


def path(root, name, scenario):
    return root / f"{name}_{scenario}.npz"


def run_grid(root, source, stage, split, methods, builder, workers, *, windows=None):
    sim.lock(source)
    if windows is None:
        windows = cal.prepare(source, split)
    blocks = cal.blocks(windows)
    contexts = list(sim.grid(windows, stage))
    expected = {}
    for ds, role, q, level, _ in contexts:
        for name in methods:
            spec = builder(ds, role, name, list(blocks).index(ds))
            if spec is not None:
                expected[ds, role, q, level, name] = spec

    def provider(ds, level, start):
        b = blocks[ds]
        return b["rows"], 1.0, source / "prior.json", b["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        return expected.get((ds, scenario, 1, blocks[ds]["load"], name))

    sim.run.phase.run_stage(
        root,
        stage,
        dict.fromkeys(methods),
        workers,
        contexts=contexts,
        configure=configure,
        data_provider=provider,
    )
    sim.lock(source)
    return credit.verify_grid(root, stage, blocks, expected)


def gate(source, scenario, d, model=None, flip=-1, seed=None):
    spec = sim.run.spec(source / "prior.json", scenario, d, model, flip, seed)
    spec["phase_gate"].update(
        audit_forecasts=True,
        freeze_estimator=False,
        local_residual=cal.selection(source)["kernel"],
    )
    return spec


def freeze(root, source):
    sim.lock(source)
    files = [path(root, m, s) for m in HEADS for s in sim.run.ROLES]
    files.extend([root / "split_online_events.json", root / "heads.json"])
    cal.pin(
        root / "heads_frozen.json",
        {
            "source": sg.sha(source / "frozen.json"),
            "weights": {p.name: sg.sha(p) for p in files},
        },
    )


def fit(root, source, workers):
    torch.set_num_threads(1)
    sim.lock(source)
    events = v5.training_rows(source, "teacher")
    cal.pin(source / "teacher_map.json", events)
    batch = tc.teacher(events, len(CROSS_FEATURES))
    penalty = v5.paired_loss(events)
    stats = {}
    for name in HEADS[:2]:
        torch.manual_seed(27)
        model = train.clone(
            batch, penalty if name == "split_bc" else None, actor=SeparateHeads()
        )
        stats[name] = {
            "ce": train.bc_loss(model, batch).item(),
            "interaction_loss": penalty(model).item(),
        }
        for scenario in sim.run.ROLES:
            train.save(
                model.branch(scenario), path(root, name, scenario), CROSS_FEATURES
            )

    methods = sim.methods("online")

    def configure(ds, scenario, name, index):
        d, i = methods[name]
        if scenario == sim.CO and d:
            return None
        seed = 7300 + 3 * index + (2 if scenario == sim.CO else d)
        return gate(source, scenario, d, path(root, "split_bc", scenario), i, seed)

    groups = run_grid(
        root, source, "split_online", "online", methods, configure, workers
    )
    online = credit.events(groups)
    samples = []
    for e in online:
        s = e["state"]
        e["advantage"] = tc.event_advantage(e) if e["changed_order"] else 0.0
        samples.append((s["x"], s["action"], s["logp"], e["advantage"], 1.0))
    cal.pin(root / "split_online_events.json", online)
    stats["ppo"] = train.optimize(
        model,
        torch.optim.Adam(model.parameters(), lr=0.006),
        batch,
        samples,
        0.25,
        [],
        penalty=penalty,
    )
    for scenario in sim.run.ROLES:
        train.save(
            model.branch(scenario), path(root, "split_ppo", scenario), CROSS_FEATURES
        )
    cal.pin(root / "heads.json", stats)
    freeze(root, source)
    print(stats)


def validate(root, source, workers):
    if not (root / "heads_frozen.json").exists():
        raise ValueError("fit heads first")
    freeze(root, source)

    def configure(ds, scenario, name, index):
        return gate(source, scenario, True, path(root, name, scenario))

    run_grid(root, source, "heads_eval", "validation", HEADS, configure, workers)
    freeze(root, source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    fit(args.root.resolve(), args.source.resolve(), args.workers)
    validate(args.root.resolve(), args.source.resolve(), args.workers)
