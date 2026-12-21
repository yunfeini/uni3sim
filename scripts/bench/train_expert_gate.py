"""Distill paired uni3sim results and fine-tune the categorical gate on fresh rollouts."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import run_replica_grid as rr

sys.path.insert(0, str(rr.ROOT / "src/serving/schedule/policy"))
from expert_gate import ACTIONS, DYNAMIC_DIM, STATIC_DIM

TEACHER = rr.BENCH / "two_scenario_four_load"
SOURCES = ("burstgpt2_full", "burstgpt3_full", "azure_full")


def calibration(dataset):
    from servegen_data import require_training_source
    require_training_source(dataset)
    path = TEACHER / "colocated/traces" / f"{dataset}_full.csv"
    rows, _ = rr.grid._load_full_trace(path, 4096, 8192)
    # Fail closed if the archived grid was sampled using another protocol.
    full, _ = rr.grid._load_full_trace(
        rr.BENCH / "full_source_traces" / f"{dataset}.csv", 4096, 8192, sample_rows=200)
    for scenario in rr.grid.DEFAULT_SCENARIOS:
        other = TEACHER / scenario / "traces" / path.name
        if other.read_bytes() != path.read_bytes():
            raise ValueError("unpaired teacher traces")
    if len(rows) != 200 or any(
        abs(a["arrival_s"] - b["arrival_s"]) > 1e-6
        or a["input_tokens"] != b["input_tokens"]
        or a["output_tokens"] != b["output_tokens"]
        for a, b in zip(full, rows, strict=True)
    ):
        raise ValueError("teacher split mismatch")
    return rows


def context(rows, scenario, scale, queues):
    # Historical traffic profile, never computed from the evaluation slice.
    prompt = np.mean([r["input_tokens"] for r in rows])
    rate = (len(rows) - 1) * 10 * scale / (rows[-1]["arrival_s"] - rows[0]["arrival_s"])
    return [1. if scenario == "pd_disagg" else -1.,
            math.log(prompt / 500.), math.log(rate / queues / 25.) / 2.]


def teacher_map(profiles):
    from servegen_data import require_training_source
    for dataset in profiles:
        require_training_source(dataset)
    result = []
    for scenario in rr.grid.DEFAULT_SCENARIOS:
        with (TEACHER / scenario / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for dataset, profile in profiles.items():
            for level, scale in rr.grid.LOAD_SCALES[dataset].items():
                members = [r for r in rows if r["dataset"] == dataset and r["load"] == level]
                by_name = {r["policy"]: r for r in members}
                if (len(members) != len(rr.grid.DEFAULT_POLICIES)
                        or set(by_name) != set(rr.grid.DEFAULT_POLICIES)
                        or any(r["scenario"] != scenario or float(r["scale"]) != scale
                               or r["status"] not in ("ok", "cached")
                               or int(r["completed"]) != len(profile)
                               or int(r["requests"]) != len(profile)
                               or not math.isfinite(float(r["reward"])) for r in members)):
                    raise ValueError(f"incomplete teacher grid: {scenario}/{dataset}/{level}")
                rewards = {name: float(by_name[name]["reward"]) for name in by_name}
                if any(float(by_name[name]["preemptions"]) for name in ACTIONS):
                    raise ValueError("preemptive run cannot label a non-preemptive gate")
                best = max(ACTIONS, key=rewards.get)
                gain = rewards[best] - rewards["fcfs"]
                if gain <= .001 * abs(rewards["fcfs"]):
                    best = "fcfs"
                result.append(dict(dataset=dataset, scenario=scenario, load=level,
                                   scale=scale, queues=1, rewards=rewards, action=best,
                                   context=context(profile, scenario, scale, 1)))
    return result


def save_actor(actor, path):
    arrays = {name: v.detach().numpy() for name, v in actor.state_dict().items()}
    if path.exists():
        # Cached trajectory log-probabilities refer to this exact actor.
        with np.load(path, allow_pickle=False) as previous:
            np.testing.assert_array_equal(previous["actions"], ACTIONS)
            for name, array in arrays.items():
                np.testing.assert_array_equal(previous[name], array,
                                              err_msg="actor changed, use a fresh directory")
        return
    np.savez(path, actions=ACTIONS, **arrays)


def clone(teacher):
    import torch
    from torch import nn
    actor = nn.Sequential(nn.Linear(STATIC_DIM + DYNAMIC_DIM, 24), nn.Tanh(),
                          nn.Linear(24, 16), nn.Tanh(), nn.Linear(16, len(ACTIONS)))
    # Static map cannot supervise within-episode inputs. Let PPO learn them.
    with torch.no_grad():
        actor[0].weight[:, STATIC_DIM:].zero_()
    x = torch.tensor([r["context"] + [0.] * DYNAMIC_DIM for r in teacher])
    y = torch.tensor([ACTIONS.index(r["action"]) for r in teacher])
    opt = torch.optim.Adam(actor.parameters(), lr=.02)
    for _ in range(150):
        loss = nn.functional.cross_entropy(actor(x), y, label_smoothing=.18)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("BC train agreement", int((actor(x).argmax(1) == y).sum()), "/", len(y), flush=True)
    return actor


def gate_spec(weights, x, seed=None):
    spec = rr.grid._policy_spec("v19", {"v19": rr.ACTOR})
    spec["expert_gate"] = dict(weights=str(weights.resolve()), context=x,
                               sample=seed is not None, seed=seed or 0)
    return spec


def rollouts(out, profiles, weights, iteration, workers, seed):
    memory = rr.BENCH / "configs/qwen3-4b-k4.json"
    pd_memory, _ = rr.grid._derive_pd_memory_policy(memory, out)
    jobs = []
    for dataset in ("burstgpt2_full", "azure_full"):
        rows = profiles[dataset]
        start = 24 * iteration
        trace = rr.lane_trace(out, dataset, rows[start:start+24], 10.)
        scale = rr.grid.LOAD_SCALES[dataset]["high"]
        for scenario in rr.grid.DEFAULT_SCENARIOS:
            args = rr.simulation_args(out / scenario, scenario,
                                      memory if scenario == "colocated" else pd_memory)
            for trial in range(3):
                s = seed + 100 * iteration + len(jobs)
                spec = gate_spec(weights, context(rows, scenario, scale, 1), s)
                cell = dict(dataset=dataset, scenario=scenario, scale=scale,
                            load="high", policy=f"sample{trial}", spec=spec)
                jobs.append((args, cell, trace))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(rr.run_lane, *job) for job in jobs]
        runs = []
        for future in futures:
            rec = future.result()
            payload = rr.grid._load_payload(Path(rec["result_json"]))
            stats = rr.grid.policy_stats_by_pool(payload)
            steps = [step for v in stats.values() for step in v["expert_gate"]["trajectory"]]
            runs.append(dict(dataset=rec["dataset"], scenario=rec["scenario"],
                             reward=rec["reward"], steps=steps, result=rec["result_json"]))
            print(rec["dataset"], rec["scenario"], rec["reward"], len(steps), flush=True)
    (out / "trajectories.json").write_text(json.dumps(runs, indent=2))
    return runs


def update(actor, runs, optimizer):
    """Clipped PPO surrogate with a leave-one-out terminal reward baseline."""
    import torch
    samples = []
    for r in runs:
        others = [s["reward"] for s in runs if s is not r
                  and (s["dataset"], s["scenario"]) == (r["dataset"], r["scenario"])]
        if not others:
            raise ValueError("PPO needs paired trajectories")
        baseline = np.mean(others)
        adv = float((r["reward"] - baseline) / max(abs(baseline), .1))
        samples.extend((step, adv) for step in r["steps"])
    if not samples or not any(a != 0 for _, a in samples):
        raise ValueError("no informative on-policy decisions")
    x = torch.tensor([s["x"] for s, _ in samples])
    actions = torch.tensor([s["action"] for s, _ in samples])
    old = torch.tensor([s["logp"] for s, _ in samples])
    advantages = torch.tensor([a for _, a in samples])
    advantages /= advantages.square().mean().sqrt().clamp_min(1e-6)
    for epoch in range(5):
        dist = torch.distributions.Categorical(logits=actor(x))
        logp = dist.log_prob(actions)
        if epoch == 0:
            torch.testing.assert_close(logp.detach(), old, rtol=1e-5, atol=1e-5)
        ratio = (logp - old).exp()
        objective = torch.minimum(advantages * ratio, advantages * ratio.clamp(.8, 1.2))
        loss = -objective.mean() - .005 * dist.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), .5)
        optimizer.step()
    return dict(decisions=len(samples), loss=float(loss.detach()),
                max_ratio_change=float((ratio.detach() - 1.).abs().max()))


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--rounds", type=int, choices=range(9), default=2)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    profiles = {name: calibration(name) for name in SOURCES}
    teacher = teacher_map(profiles)
    teacher_path = out / "teacher.json"
    if teacher_path.exists() and json.loads(teacher_path.read_text()) != teacher:
        p.error("teacher changed, use a fresh output directory")
    teacher_path.write_text(json.dumps(teacher, indent=2))
    actor = clone(teacher)
    weights = out / "bc.npz"
    save_actor(actor, weights)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.003)
    history = []
    for i in range(a.rounds):
        runs = rollouts(out / f"round{i+1}", profiles, weights, i, a.workers, a.seed)
        history.append(update(actor, runs, optimizer))
        print(history[-1], flush=True)
        weights = out / f"ppo{i+1}.npz"
        save_actor(actor, weights)
        (out / "history.json").write_text(json.dumps(dict(seed=a.seed, rounds=history), indent=2))


if __name__ == "__main__":
    main()
