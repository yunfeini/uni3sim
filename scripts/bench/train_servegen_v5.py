"""Fit a controlled BC ablation and paired event actor, then on-policy PPO."""

import argparse
import json
from pathlib import Path

import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
import torch
import train_cross as tc
import train_phase_gate as train
from phase_gate import CROSS_FEATURES
from torch.nn.functional import smooth_l1_loss
from train_interaction import contrast


def paired_loss(rows):
    samples = []
    for c, a, b in credit.contrasts(rows):
        if not c["informative"]:
            continue
        # A single scale for all four returns keeps the downstream contrast signed.
        samples.append((a["state"]["x"], b["state"]["x"], c["relative"] / 0.01))
    if not samples:
        raise ValueError("no matched interaction labels")
    x, y, target = map(torch.tensor, zip(*samples))
    target = target.clamp(-3, 3)

    def penalty(actor):
        return 0.1 * smooth_l1_loss(contrast(actor, x, y), target)

    return penalty


def training_rows(root, stage):
    if stage not in ("teacher", "online"):
        raise ValueError("validation cannot supply gradients")
    return credit.events(credit.verified(root, stage))


def fit(root, online):
    torch.set_num_threads(1)
    rows = training_rows(root, "teacher")
    cal.pin(root / "teacher_map.json", rows)
    batch = tc.teacher(rows, len(CROSS_FEATURES))
    penalty = paired_loss(rows)
    stats = {"teacher": len(rows), "used": len(batch[0])}
    for name in sim.MODELS[:2]:
        torch.manual_seed(27)
        actor = train.clone(batch, penalty if name == "paired_bc" else None)
        train.save(actor, root / (name + ".npz"), CROSS_FEATURES)
        stats[name] = {
            "ce": train.bc_loss(actor, batch).item(),
            "penalty": penalty(actor).item(),
        }
    if online:
        fresh = training_rows(root, "online")
        samples = []
        for e in fresh:
            step = e["state"]
            e["advantage"] = tc.event_advantage(e) if e["changed_order"] else 0.0
            samples.append(
                (step["x"], step["action"], step["logp"], e["advantage"], 1.0)
            )
        cal.pin(root / "online_events.json", fresh)
        opt = torch.optim.Adam(actor.parameters(), lr=0.006)
        stats["ppo"] = train.optimize(
            actor, opt, batch, samples, 0.25, [], penalty=penalty
        )
        train.save(actor, root / "paired_ppo.npz", CROSS_FEATURES)
        sim.lock(root, create=True)
    cal.pin(root / ("training.json" if online else "cloning.json"), stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=cal.ROOT)
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    fit(args.root.resolve(), args.online)
