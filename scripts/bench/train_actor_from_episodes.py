#!/usr/bin/env python3
"""Train the compact DBS actor on uni3sim-collected policy episodes.

Consumes ``episodes.jsonl`` from ``collect_policy_episodes.py``: every run
carries the per-window 147-dim observation the policy controller built, the
fixed knobs it used and the simulator reward.  The per-context teacher map
picks the best archetype; stage 1 clones the winner with BC (preempt BCE +
position MSE).  Stage 2 is advantage-weighted regression (offline RL): the
same loss reweighted by ``exp((R - V_context) / beta)`` over *all* archetype
runs, so better-than-average actions are reinforced without new rollouts.

Run with a torch-capable Python from the DBS environment, e.g.
``/data4/nyf/workspace/.venv/bin/python``; uni3sim itself never needs torch.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

LN_GAMMA_LO = math.log(0.05)
LN_GAMMA_HI = math.log(5.0)
LN_CAP_HI = math.log(1e4)
LN_TAU_LO = math.log(0.1)
LN_TAU_HI = math.log(10.0)


def _clip(value, low, high):
    return max(low, min(high, value))


def knobs_to_positions(gamma, cap, tau, t_est_s):
    """Invert the geometric mapping in v10_knobs_from_weights (geo=True)."""
    gamma = _clip(float(gamma), 0.05, 5.0)
    cap = _clip(float(cap), 1.0, 1e4)
    ratio = _clip(float(tau) / max(float(t_est_s), 1e-6), 0.1, 10.0)
    w0 = (2.0 * math.log(gamma) - (LN_GAMMA_HI + LN_GAMMA_LO)) / (
        LN_GAMMA_HI - LN_GAMMA_LO)
    w1 = 2.0 * math.log(cap) / LN_CAP_HI - 1.0
    w2 = (2.0 * math.log(ratio) - (LN_TAU_HI + LN_TAU_LO)) / (
        LN_TAU_HI - LN_TAU_LO)
    return [_clip(w0, -1.0, 1.0), _clip(w1, -1.0, 1.0),
            _clip(w2, -1.0, 1.0)]


def load_runs(path):
    runs = []
    with Path(path).open() as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("status") not in ("ok", "cached"):
                continue
            windows = record.get("window_records") or []
            usable = [window for window in windows
                      if window.get("features")]
            if not usable or record.get("reward") is None:
                continue
            record["_usable_windows"] = usable
            runs.append(record)
    if not runs:
        raise SystemExit(f"{path}: no usable runs with window records")
    return runs


def context_key(run):
    return (run["context"], run["scale"])


def build_teacher_map(runs):
    groups = {}
    for run in runs:
        groups.setdefault(context_key(run), []).append(run)
    teacher = {}
    for key, members in groups.items():
        best = max(members, key=lambda run: float(run["reward"]))
        teacher[key] = best
    return teacher


def _sample_rows(runs, teacher, *, only_winner):
    rows = []
    for run in runs:
        key = context_key(run)
        winner = teacher[key]
        if only_winner and run is not winner:
            continue
        reward = float(run["reward"])
        context_rewards = [
            float(member["reward"]) for member in runs
            if context_key(member) == key]
        baseline = sum(context_rewards) / len(context_rewards)
        rows.append({
            "context": key,
            "name": run["name"],
            "reward": reward,
            "advantage": reward - baseline,
            "winner": run is winner,
            "windows": run["_usable_windows"],
            "preempt": bool(run.get("knobs", {}).get("preempt")),
        })
    return rows


def make_arrays(runs, teacher, *, only_winner):
    xs, pos, pre, weights, winners = [], [], [], [], []
    for run in _sample_rows(runs, teacher, only_winner=only_winner):
        for window in run["windows"]:
            gamma = window.get("gamma")
            cap = window.get("cap")
            tau = window.get("tau")
            t_est = window.get("t_est_s")
            if gamma is None or cap is None or tau is None or t_est is None:
                continue
            xs.append(np.asarray(window["features"], dtype=np.float32))
            pos.append(knobs_to_positions(gamma, cap, tau, t_est))
            pre.append(1.0 if window.get("preempt") else 0.0)
            weights.append(run["advantage"])
            winners.append(1.0 if run["winner"] else 0.0)
    if not xs:
        raise SystemExit("no training rows")
    return {
        "x": np.stack(xs), "pos": np.asarray(pos, dtype=np.float32),
        "pre": np.asarray(pre, dtype=np.float32),
        "adv": np.asarray(weights, dtype=np.float64),
        "winner": np.asarray(winners, dtype=np.float32),
    }


def _weighted_terms(actor, batch, device, weights=None):
    import torch

    x = torch.as_tensor(batch["x"], dtype=torch.float32, device=device)
    hint = torch.ones(x.shape[0], dtype=torch.float32, device=device)
    action = actor.action_mean(x, hint=hint)
    pos_hat = torch.tanh(torch.clamp(action[:, 1:4], -6.0, 6.0))
    pos_target = torch.as_tensor(batch["pos"], dtype=torch.float32,
                                 device=device)
    pre_target = torch.as_tensor(batch["pre"], dtype=torch.float32,
                                 device=device)
    pre_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        action[:, 0], pre_target, reduction="none")
    pos_loss = ((pos_hat - pos_target) ** 2).sum(dim=-1)
    if weights is not None:
        w = torch.as_tensor(weights, dtype=torch.float32, device=device)
        denom = w.sum().clamp_min(1e-8)
        pre_loss = (pre_loss * w).sum() / denom
        pos_loss = (pos_loss * w).sum() / denom
    else:
        pre_loss = pre_loss.mean()
        pos_loss = pos_loss.mean()
    loss = pre_loss + pos_loss
    return loss, float(pre_loss.detach().cpu()), float(pos_loss.detach().cpu()), action, pos_hat


def _evaluate(actor, batch, device):
    import torch

    with torch.no_grad():
        loss, pre_loss, pos_loss, action, pos_hat = _weighted_terms(
            actor, batch, device)
        pre_acc = float(((action[:, 0] > 0.0)
                         == (torch.as_tensor(batch["pre"]) > 0.5))
                        .float().mean().cpu())
    return {"loss": float(loss.cpu()), "pre_loss": pre_loss,
            "pos_loss": pos_loss, "preempt_accuracy": pre_acc}


def _phase(actor, optimizer, batch, device, steps, batch_size, seed,
           weights=None, progress=False):
    import torch

    rng = np.random.default_rng(seed)
    n = batch["x"].shape[0]
    history = []
    for step in range(steps):
        index = rng.integers(0, n, size=min(batch_size, n))
        sub = {key: value[index] for key, value in batch.items()}
        sub_weights = None if weights is None else weights[index]
        loss, pre_loss, pos_loss, _, _ = _weighted_terms(
            actor, sub, device, sub_weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        optimizer.step()
        history.append((step, float(loss.detach().cpu()), pre_loss, pos_loss))
        if progress and (step + 1) % 50 == 0:
            print(f"  step {step + 1}/{steps} loss={history[-1][1]:.4f} "
                  f"pre={pre_loss:.4f} pos={pos_loss:.4f}", flush=True)
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dbs-root", default="/data4/nyf/workspace/DBS")
    parser.add_argument(
        "--init-checkpoint",
        default="/data4/nyf/workspace/DBS/runs_rl/gauss8_v19/model_bc.pt")
    parser.add_argument("--bc-steps", type=int, default=300)
    parser.add_argument("--awr-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--awr-lr", type=float, default=1e-3)
    parser.add_argument("--beta-frac", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    dbs_root = Path(args.dbs_root).resolve()
    sys.path.insert(0, str(dbs_root / "src"))
    import torch
    from dbs.rl.checkpoint import load_rl_actor

    runs = load_runs(args.episodes)
    from servegen_data import require_training_source
    for run in runs:
        require_training_source(run.get("source"))
    teacher = build_teacher_map(runs)
    contexts = sorted(teacher, key=str)
    if len(contexts) < 2:
        raise SystemExit("need at least two contexts for a train/val split")
    rng = np.random.default_rng(args.seed)
    order = list(contexts)
    rng.shuffle(order)
    n_val = max(1, int(round(len(order) * args.val_fraction)))
    val_keys = set(order[:n_val])
    train_runs = [run for run in runs if context_key(run) not in val_keys]
    val_runs = [run for run in runs if context_key(run) in val_keys]

    train_batch = make_arrays(train_runs, teacher, only_winner=True)
    val_batch = make_arrays(val_runs, teacher, only_winner=True)
    awr_batch = make_arrays(train_runs, teacher, only_winner=False)

    reward_values = np.asarray([float(run["reward"]) for run in train_runs])
    reward_std = float(np.std(reward_values)) or 1.0
    beta = max(args.beta_frac * reward_std, 1e-3)
    awr_weights = np.exp(awr_batch["adv"] / beta)
    awr_weights = awr_weights / max(awr_weights.mean(), 1e-8)
    awr_weights = np.clip(awr_weights, 0.05, 20.0).astype(np.float32)

    loaded = load_rl_actor(args.init_checkpoint, device="cpu")
    actor = loaded.actor.to(args.device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr,
                                 weight_decay=1e-4)
    actor.train()
    print(f"train rows={train_batch['x'].shape[0]} "
          f"val rows={val_batch['x'].shape[0]} "
          f"awr rows={awr_batch['x'].shape[0]} beta={beta:.4f}", flush=True)
    bc_history = _phase(actor, optimizer, train_batch, args.device,
                        args.bc_steps, args.batch_size, args.seed + 1,
                        progress=args.progress)
    bc_val = _evaluate(actor, val_batch, args.device)
    for group in optimizer.param_groups:
        group["lr"] = args.awr_lr
    awr_history = _phase(actor, optimizer, awr_batch, args.device,
                         args.awr_steps, args.batch_size, args.seed + 2,
                         weights=awr_weights, progress=args.progress)
    awr_val = _evaluate(actor, val_batch, args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "model.pt"
    sidecar = out_dir / "model.json"
    torch.save({key: value.detach().cpu()
                for key, value in actor.state_dict().items()}, checkpoint)
    shutil.copyfile(Path(args.init_checkpoint).with_suffix(".json"), sidecar)

    winners = {}
    for key, run in teacher.items():
        winners[str(key)] = run["name"]
    report = {
        "episodes": str(Path(args.episodes).resolve()),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "sidecar": str(sidecar.resolve()),
        "contexts": len(contexts),
        "train_contexts": len(contexts) - n_val,
        "val_contexts": n_val,
        "teacher_winners": winners,
        "bc": {"final": bc_history[-1], "val": bc_val},
        "awr": {"final": awr_history[-1] if awr_history else None,
                "val": awr_val,
                "beta": beta,
                "weight_mean": float(awr_weights.mean()),
                "weight_max": float(awr_weights.max())},
        "reward_std": reward_std,
    }
    (out_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"checkpoint": str(checkpoint), "bc_val": bc_val,
                      "awr_val": awr_val,
                      "teacher_winners": winners}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
