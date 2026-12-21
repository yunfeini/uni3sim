"""Fit a paired effect penalty to the same P states used by the event BC model."""
import argparse
import json
from pathlib import Path

import torch

import cross_study as study
import train_cross as tc
from phase_gate import CROSS_FEATURES, FEATURES


def paired_targets(events):
    pairs = {}
    for e in events:
        key = (e["dataset"], e["index"])
        pairs.setdefault(key, {})[e["d"]] = e
    targets = []
    for key, group in sorted(pairs.items()):
        a, b = group[0], group[1]
        if any(a["state"][k] != b["state"][k] for k in ("candidates", "pressure", "t", "order")):
            raise ValueError("mismatched P state across D strategies")
        x, y = a["state"]["x"], b["state"]["x"]
        i = len(FEATURES)
        if x[:i] != y[:i] or x[i] != 0 or y[i] != 1 or x[i+1:] != y[i+1:]:
            raise ValueError("only the D action rule may differ")
        g, h = [r["delta_shortest"] / max(abs(r["reward"]), .1) for r in (a, b)]
        if min(abs(g), abs(h)) < .0001:
            continue
        # Match the contrast between clipped teacher log odds, including equal-sign cases.
        def logit(z):
            return max(-1.5, min(1.5, z/.01))
        targets.append((x, y, logit(h)-logit(g), g*h < 0))
    if not targets:
        raise ValueError("no common support")
    return tuple(map(torch.tensor, zip(*targets)))


def contrast(actor, x, y):
    def odds(u):
        logits = actor(u)
        return logits[:, 1] - logits[:, 0]
    return odds(y) - odds(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    root = p.parse_args().root
    torch.set_num_threads(1)
    events = tc.collect(root, "teacher")
    x, y, target, reversed_sign = paired_targets(events)
    batch = tc.teacher(events, len(CROSS_FEATURES))
    stats = {}
    for name, coefficient in (("cross_bc", 0.), ("interaction_bc", .15)):
        torch.manual_seed(27)
        def penalty(actor):
            return coefficient * (contrast(actor, x, y)-target).square().mean()
        actor = tc.train.clone(batch, penalty if coefficient else None)
        tc.train.save(actor, root / (name+".npz"), CROSS_FEATURES)
        with torch.no_grad():
            a, b = actor(x).argmax(1), actor(y).argmax(1)
            correct = ((b-a)*target > 0) & reversed_sign
            stats[name] = dict(common=len(x), reversals=int(reversed_sign.sum()),
                               correct_reversals=int(correct.sum()), switches=int((a!=b).sum()),
                               error=float((contrast(actor, x, y)-target).abs().mean()))
    print(stats)
    (root / "interaction_fit.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
