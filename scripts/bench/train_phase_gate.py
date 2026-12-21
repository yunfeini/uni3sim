"""Stage-specific paired teachers, event BC and teacher-regularized online PPO."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import run_phase_study as study

sys.path.insert(0, str(study.rr.ROOT / "src/serving/schedule/policy"))
from phase_gate import ACTIONS, FEATURES


def episodes(path):
    from servegen_data import require_training_source
    groups = {}
    for line in path.read_text().splitlines():
        data = json.loads(line)
        *ctx, method = data["key"]
        require_training_source(ctx[0])
        if set(data["lanes"]) != {"0"} or ctx[2] != 1:
            raise ValueError("training requires single-lane episodes")
        rec = data["lanes"]["0"][1]
        payload = json.loads(Path(rec["result_json"]).read_text())
        pools = study.rr.grid.policy_stats_by_pool(payload)
        by_role = {s["phase_gate"]["role"]: s["phase_gate"] for s in pools.values()}
        roles = {"colocated"} if ctx[1] == "colocated" else {"prefill", "decode"}
        if set(by_role) != roles or not math.isfinite(rec["reward"]):
            raise ValueError("invalid phase feedback")
        group = groups.setdefault(tuple(ctx), {})
        signature = payload["arrival_process"]["request_stream_sha256"]
        if method in group or any(r["signature"] != signature for r in group.values()):
            raise ValueError("unpaired training grid")
        group[method] = dict(signature=signature, reward=rec["reward"], pools=by_role)
    return groups


def build_map(groups):
    # Toggle just one pool while keeping the other pool's ordering fixed.
    comparisons = {"prefill": (("arrival", "prompt"), ("response", "phase")),
                   "decode": (("arrival", "response"), ("prompt", "phase")),
                   "colocated": (("arrival", "phase"),)}
    table = []
    for ctx, policies in sorted(groups.items()):
        if set(policies) != set(study.FIXED) - ({"response"} if ctx[1] == "colocated" else set()):
            raise ValueError("incomplete teacher grid")
        for role in sorted(policies["arrival"]["pools"]):
            for left, right in comparisons[role]:
                a, b = policies[left], policies[right]
                gap = (b["reward"] - a["reward"]) / max(abs(a["reward"]), .1)
                # Smooth only the binary expert probability, never the key parameters.
                p = float(1 / (1 + np.exp(-np.clip(gap / .04, -1.2, 1.2))))
                xs = [s["x"] for r in (a, b) for s in r["pools"][role]["trajectory"]]
                table.append(dict(context=ctx, role=role, methods=[left, right],
                                  rewards=[a["reward"], b["reward"]], gap=gap,
                                  p_shortest=p, states=xs))
    return table


def teacher_batch(table):
    rows = []
    for row in table:
        if abs(row["gap"]) < .0001:
            continue
        n = len(row["states"])
        for x in row["states"]:
            rows.append((x, row["p_shortest"], min(abs(row["gap"]), .1)/n))
    if not rows:
        raise ValueError("no informative phase comparisons")
    x, target, weight = map(torch.tensor, zip(*rows))
    return x, target, weight / weight.sum()


def bc_loss(actor, batch):
    x, target, weight = batch
    logp = actor(x).log_softmax(-1)
    return -((target * logp[:, 1] + (1-target) * logp[:, 0]) * weight).sum()


def clone(batch, penalty=None, *, actor=None):
    if actor is None:
        actor = nn.Sequential(nn.Linear(batch[0].shape[1], 16), nn.Tanh(), nn.Linear(16, 8),
                              nn.Tanh(), nn.Linear(8, 2))
    opt = torch.optim.AdamW(actor.parameters(), lr=.01)
    for _ in range(80):
        loss = bc_loss(actor, batch)
        if penalty is not None:
            loss = loss + penalty(actor)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return actor


def save(actor, path, features=FEATURES):
    arrays = {k: v.detach().numpy() for k, v in actor.state_dict().items()}
    if path.exists():
        with np.load(path) as stored:
            np.testing.assert_array_equal(stored["features"], features)
            np.testing.assert_array_equal(stored["actions"], ACTIONS)
            for k, v in arrays.items():
                np.testing.assert_array_equal(stored[k], v, err_msg="changed actor, use a fresh root")
        return
    np.savez(path, features=features, actions=ACTIONS, **arrays)


def update(actor, opt, batch, groups, anchor):
    rows, feedback = [], []
    for ctx, policies in sorted(groups.items()):
        if len(policies) < 2:
            raise ValueError("need repeated on-policy samples")
        for name, run in policies.items():
            others = [r["reward"] for k, r in policies.items() if k != name]
            baseline = sum(others) / len(others)
            adv = (run["reward"] - baseline) / max(abs(baseline), .1)
            steps = [s for p in run["pools"].values() for s in p["trajectory"]]
            feedback.append(dict(ctx=ctx, sample=name, reward=run["reward"],
                                 advantage=adv, decisions=len(steps)))
            for step in steps:
                rows.append((step["x"], step["action"], step["logp"], adv, 1/len(steps)))
    return optimize(actor, opt, batch, rows, anchor, feedback)


def optimize(actor, opt, batch, rows, anchor, feedback, *, penalty=None):
    if not rows:
        raise ValueError("no conflicting decisions")
    x, act, old, adv, weights = map(torch.tensor, zip(*rows))
    active = (adv.abs() > 1e-7).float()
    weights = weights * active
    weights /= weights.sum().clamp_min(1e-6)
    adv = (adv / ((weights * adv.square()).sum().sqrt().clamp_min(.01))).clamp(-3, 3)
    with torch.no_grad():
        initial = actor(x)
        logp0 = initial.log_softmax(1).gather(1, act[:, None]).squeeze(1)
        torch.testing.assert_close(logp0, old, rtol=1e-5, atol=1e-5)
    for _ in range(6 if active.sum() else 0):
        dist = torch.distributions.Categorical(logits=actor(x))
        ratio = (dist.log_prob(act) - old).exp()
        obj = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
        loss = -(weights * (obj + .01 * dist.entropy())).sum() + anchor * bc_loss(actor, batch)
        if penalty is not None:
            loss = loss + penalty(actor)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), .5)
        opt.step()
    with torch.no_grad():
        final = actor(x)
        return dict(decisions=len(rows), informative=int(active.sum()),
                    changed=int((initial.argmax(1) != final.argmax(1)).sum()),
                    max_probability_shift=float((initial.softmax(1)-final.softmax(1)).abs().max()),
                    bc_loss=float(bc_loss(actor, batch)), feedback=feedback)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--rounds", type=int, choices=(0, 1, 2), default=2)
    a = p.parse_args()
    root = a.root.resolve()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    table = build_map(episodes(root / "teacher/lanes.jsonl"))
    batch = teacher_batch(table)
    actor = clone(batch)
    history = dict(seed=a.seed, features=FEATURES, actions=ACTIONS,
                   bc_loss=float(bc_loss(actor, batch).detach()), bc_rows=len(batch[0]), rounds=[])
    print(history, flush=True)
    weights = root / "bc2.npz"
    save(actor, weights)
    (root / "teacher_map.json").write_text(json.dumps(table, indent=2))
    opt = torch.optim.Adam(actor.parameters(), lr=.006)
    for i in range(1, a.rounds + 1):
        stage = f"round{i}"
        study.run_stage(root, stage, {f"sample{j}": weights for j in range(3)},
                        a.workers, sample_seed=a.seed + 100*i)
        group = episodes(root / stage / "lanes.jsonl")
        stats = update(actor, opt, batch, group, anchor=.25)
        history["rounds"].append(stats)
        print({k:v for k,v in stats.items() if k != "feedback"}, flush=True)
        weights = root / f"ppo{i}.npz"
        save(actor, weights)
        (root / "training.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()

