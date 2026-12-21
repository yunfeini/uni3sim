"""Learn from paired one-event interventions, then update on fresh policy rollouts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import cross_study as study
import train_phase_gate as train
from phase_gate import CROSS_FEATURES, FEATURES


def pair(base, alt, index, role="prefill"):
    if base["signature"] != alt["signature"]:
        raise ValueError("mismatched interventions")
    a, b = [run["pools"][role]["trajectory"] for run in (base, alt)]
    if a[:index] != b[:index] or min(len(a), len(b)) <= index:
        raise ValueError("missing event or divergent history")
    left, right = a[index], b[index]
    if any(left[k] != right[k] for k in ("t", "candidates", "order", "x", "pressure")):
        raise ValueError("different pre-action states")
    if left["action"] == right["action"] or right["logp"] is not None:
        raise ValueError("invalid counterfactual action")
    reward, other = base["reward"], alt["reward"]
    delta = reward - other
    return dict(index=index, state=left, alternate_dispatch=right["dispatch"],
                changed_order=left["dispatch"] != right["dispatch"],
                changed_set=set(left["dispatch"]) != set(right["dispatch"]),
                reward=reward, alternate=other, delta_shortest=delta if left["action"] else -delta)


def collect(root, stage):
    groups = train.episodes(root / stage / "lanes.jsonl")
    if {c[0] for c in groups} != set(study.TRAIN_DS):
        raise ValueError("incomplete event grid")
    result = []
    for ctx, policies in sorted(groups.items()):
        for d in (0, 1):
            base = policies[f"d{d}_-1"]
            n = len(base["pools"]["prefill"]["trajectory"])
            for i in range(min(n, 6 if ctx[0] == "burstgpt2_full" else 5)):
                sample = pair(base, policies[f"d{d}_{i}"], i)
                result.append(dict(dataset=ctx[0], d=d, **sample))
    if not result:
        raise ValueError("no P conflicts")
    return result


def teacher_label(event):
    gap = event["delta_shortest"] / max(.1, abs(event["reward"]))
    used = event["changed_order"] and abs(gap) >= .0001
    p = float(1/(1+np.exp(-np.clip(gap/.01, -1.5, 1.5))))
    return dict(gap=gap, used=used, p_shortest=p, weight=min(abs(gap), .025) if used else 0.)


def teacher(events, width):
    rows = []
    for e in events:
        label = teacher_label(e)
        if label["used"]:
            x = e["state"]["x"].copy()
            x[width:] = [0.] * (len(x) - width)
            rows.append((x, label["p_shortest"], label["weight"]))
    if not rows:
        raise ValueError("no informative paired events")
    x, p, w = map(torch.tensor, zip(*rows))
    return x, p, w/w.sum()


def event_advantage(e):
    # V(s) = p(a|s) Q(s,a) + (1-p(a|s)) Q(s,1-a).
    # Normalize by a symmetric scale so it cannot depend on the sampled action.
    p = math.exp(e["state"]["logp"])
    scale = max(.1, (abs(e["reward"]) + abs(e["alternate"])) / 2)
    return (1-p) * (e["reward"] - e["alternate"]) / scale


def trajectory_clone(root):
    # Same pre-action states and optimizer. Only the source of the P labels changes.
    base = train.episodes(root / "teacher/lanes.jsonl")
    whole = train.episodes(root / "whole/lanes.jsonl")
    events = []
    for ctx in sorted(base):
        for d in (0, 1):
            a, b = base[ctx][f"d{d}_-1"], whole[ctx][f"d{d}"]
            if a["signature"] != b["signature"]:
                raise ValueError("different teacher streams")
            for state in a["pools"]["prefill"]["trajectory"]:
                events.append(dict(state=state, reward=a["reward"], changed_order=True,
                                   delta_shortest=b["reward"]-a["reward"]))
    torch.manual_seed(27)
    torch.set_num_threads(1)
    batch = teacher(events, len(CROSS_FEATURES))
    actor = train.clone(batch)
    train.save(actor, root / "trajectory_bc.npz", CROSS_FEATURES)
    print("whole-trajectory labels", len(batch[0]))


def learn(root, online):
    torch.set_num_threads(1)
    events = collect(root, "teacher")
    (root / "event_map.json").write_text(json.dumps(events, indent=2))
    history = {}
    for name, width in (("local_bc", len(FEATURES)), ("order_bc", len(FEATURES)+1),
                        ("cross_bc", len(CROSS_FEATURES))):
        torch.manual_seed(27)
        batch = teacher(events, width)
        actor = train.clone(batch)
        with torch.no_grad():
            actor[0].weight[:, width:] = 0.
            loss = float(train.bc_loss(actor, batch))
        train.save(actor, root / (name+".npz"), CROSS_FEATURES)
        history[name] = dict(total=len(events), informative=len(batch[0]), loss=loss)
    if online:
        fresh = collect(root, "online")
        rows = []
        for event in fresh:
            s = event["state"]
            event["advantage"] = event_advantage(event)
            rows.append((s["x"], s["action"], s["logp"], event["advantage"], 1.))
        (root / "online_events.json").write_text(json.dumps(fresh, indent=2))
        opt = torch.optim.Adam(actor.parameters(), lr=.006)
        history["cross_ppo"] = train.optimize(actor, opt, batch, rows, .25, [])
        train.save(actor, root / "cross_ppo.npz", CROSS_FEATURES)
    print(history, flush=True)
    (root / ("training.json" if online else "cloning.json")).write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--online", action="store_true")
    p.add_argument("--trajectory", action="store_true")
    args = p.parse_args()
    if args.trajectory:
        trajectory_clone(args.root.resolve())
    else:
        learn(args.root.resolve(), args.online)
