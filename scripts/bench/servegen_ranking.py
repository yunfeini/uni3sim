"""Fit conditional survival mixtures with calibration, pair order and reward losses."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import report_servegen_v6 as report
import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_data as sg
import servegen_handoff as handoff
import servegen_heads as heads
import torch
from phase_gate import RankedResidual
from torch.nn.functional import softplus

ROLES = ("decode", "colocated")
LOCAL = [1.0, 0.0, 0.0, 0.0]
METHODS = ("cdf_only", "pair_order", "pair_reward")
COMPARISONS = (
    ("cdf_only", "split_ppo"),
    ("pair_order", "cdf_only"),
    ("pair_reward", "pair_order"),
    ("pair_reward", "split_ppo"),
    ("pair_reward", "local"),
)
PROBES = {"teacher": (-1, 0, 2, 4), "validation": (-1, 0, 4)}


def paired_sample(base, alt, role, i, targets):
    a, b = (v["pools"][role]["trajectory"] for v in (base, alt))
    if i >= len(a):
        if base != alt:
            raise ValueError("unreachable probe changed return")
        return None
    if i >= len(b) or a[:i] != b[:i]:
        raise ValueError("divergent pre-action history")
    left, right = a[i], b[i]
    if (
        left["action"] != 0
        or right["action"] != 1
        or left["free"] != 1
        or {**left, "action": 1, "dispatch": right["dispatch"]} != right
        or any(s["action"] for s in b[i + 1 :])
    ):
        raise ValueError("mismatched pair")
    first, second = left["candidates"][:2]
    if set(left["dispatch"]) - set(right["dispatch"]) != {first} or set(
        right["dispatch"]
    ) - set(left["dispatch"]) != {second}:
        raise ValueError("intervention did not swap exactly one admission")
    costs = []
    for rid, detail in zip((first, second), left["pair"], strict=True):
        row = targets[rid]
        remaining = row["output_tokens"] - detail["attained"]
        if detail["prompt"] != row["input_tokens"] or remaining <= 0:
            raise ValueError("wrong training target")
        # The actual output is joined only after the native branch has terminated.
        costs.append(remaining + detail["pre"] / 40.0)
    return {
        "index": i,
        "role": role,
        "state": left,
        "costs": costs,
        "base": base["reward"],
        "swap": alt["reward"],
        "gain": alt["reward"] - base["reward"],
    }


def attribute(e, base, alt):
    # Orient each term as the gain of admitting the shorter actual job.
    # When true costs tie, keep the swap direction and mark the tie explicitly.
    delta = e["costs"][0] - e["costs"][1]
    sign = -1 if delta < 0 else 1
    gain = sign * e["gain"]
    parts = {k: sign * (v - alt["parts"][k]) for k, v in base["parts"].items()}
    if not np.isclose(sum(parts.values()), gain, rtol=0, atol=1e-9):
        raise ValueError("inconsistent swap return")
    return {
        "index": e["index"],
        "role": e["role"],
        "cost_gap": delta,
        "comparable": delta != 0 and abs(gain) > 1e-8,
        "gain": gain,
        **parts,
    }


def collect(root, source, split, workers):
    probes = PROBES[split]
    kernel = cal.selection(source)["kernel"]

    def configure(ds, scenario, name, index):
        cfg = sim.run.phase.config("phase", source / "prior.json")
        cfg["phase_gate"].update(
            local_residual=kernel, rank_probe=int(name.split("_")[1])
        )
        return cfg

    groups = heads.run_grid(
        root,
        source,
        "probe_" + split,
        split,
        [f"probe_{i}" for i in probes],
        configure,
        workers,
    )
    blocks = cal.blocks(cal.prepare(source, split))
    rows, effects = [], []
    for (ds, scenario, _, level), runs in sorted(groups.items()):
        role = "decode" if scenario == sim.PD else "colocated"
        targets = {r["request_id"]: r for r in blocks[ds]["rows"]}
        for i in probes[1:]:
            base, alt = runs["probe_-1"], runs[f"probe_{i}"]
            e = paired_sample(base, alt, role, i, targets)
            if e is not None:
                rows.append({"dataset": ds, "load": level, **e})
                effects.append({"dataset": ds, **attribute(e, base, alt)})
    cal.pin(root / f"{split}_swaps.json", rows)
    cal.write(root / f"{split}_swap_effects.csv", effects)
    return rows


def crps_matrix(model, x, a, y):
    # Integral of (F_j - 1[z>=y])(F_k - 1[z>=y]) dz. The quadratic form
    # in simplex weights is exactly the CRPS of the mixture, including ties.
    parts = [m.distribution(x, a) for m in model.models]
    grid = np.unique(np.concatenate([v for v, _ in parts] + [[y]]))
    errors = []
    for v, p in parts:
        mass = np.bincount(np.searchsorted(grid, v), weights=p, minlength=len(grid))
        errors.append((mass.cumsum() - (grid >= y))[:-1])
    e = np.array(errors)
    return (e * np.diff(grid)) @ e.T


def replay(prior, kernel, windows, role, *, permute=False):
    a = int(role == "decode")
    for w in windows.values():
        model = RankedResidual(prior, kernel, LOCAL)
        pairs = w["pairs"]
        if permute:
            # Same marginal distributions and seeds as the V5 stress test.
            x_seq, y_seq = zip(*pairs)
            rng = np.random.default_rng(w["seed"] + 100000)
            pairs = zip(x_seq, rng.permutation(y_seq))
        for x, y in pairs:
            if y > a:
                yield crps_matrix(model, x, a, y - a)
                model.observe(x, y)


def differences(row):
    left, right = row["state"]["pair"]
    a, b = [np.array(r["means"]) + r["pre"] / 40.0 for r in (left, right)]
    return (a - b) / max(1.0, 0.1 * (a[0] + b[0]) / 2)


def learn(matrix, samples):
    scores = torch.as_tensor(
        np.stack([differences(r) for r in samples]), dtype=torch.float64
    )
    sign = torch.tensor([np.sign(r["costs"][0] - r["costs"][1]) for r in samples])
    gain = torch.tensor([r["gain"] for r in samples], dtype=torch.float64)
    valid = sign != 0
    if not valid.any() or gain.abs().sum() == 0:
        raise ValueError("no informative training decisions")
    mat = torch.as_tensor(matrix, dtype=torch.float64)
    result = {}
    for name in METHODS:
        logits = torch.zeros(len(LOCAL), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.05)
        for _ in range(200):
            weights = logits.softmax(0)
            delta = scores @ weights
            loss = (weights @ mat @ weights) / mat[0, 0].clamp_min(1e-8)
            if name != "cdf_only":
                loss = loss + softplus(-sign[valid] * delta[valid]).mean()
            if name == "pair_reward":
                # Expected loss relative to the better branch under logistic choices.
                loss = (
                    loss
                    + (gain.abs() * torch.sigmoid(-gain.sign() * delta)).sum()
                    / gain.abs().sum()
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
        result[name] = logits.detach().softmax(0).tolist()
    return result


def score(samples, weights):
    mismatch = []
    regret = []
    conflicts = []
    switches = 0
    for e in samples:
        gaps = differences(e)
        if weights is None:
            first, second = e["state"]["pair"]
            gap = first["prompt"] - second["prompt"]
        else:
            gap = float(gaps @ weights)
        switches += int((gaps[0] > 0) != (gap > 0))
        truth = e["costs"][0] - e["costs"][1]
        if truth:
            mismatch.append(float((truth > 0) != (gap > 0)))
            if abs(e["gain"]) > 1e-8:
                conflicts.append((truth > 0) != (e["gain"] > 0))
        regret.append(max(e["gain"], 0.0) - float(gap > 0) * e["gain"])
    return {
        "pairs": len(samples),
        "distinct_costs": len(mismatch),
        "error": mean(mismatch) if mismatch else None,
        "nonzero_gain": sum(abs(r["gain"]) > 1e-8 for r in samples),
        "comparable": len(conflicts),
        "cost_reward_conflicts": sum(conflicts),
        "switches_vs_local": switches,
        "regret": mean(regret) if regret else None,
    }


def lock(root, create=False):
    f = root / "rank_frozen.json"
    if not create and not f.exists():
        raise ValueError("fit ranking before validation")
    cal.pin(
        f,
        {
            p: sg.sha(root / p)
            for p in ("teacher_swaps.json", "rank_weights.json", "heads_frozen.json")
        },
    )


def fit(root, source, workers):
    torch.set_num_threads(1)
    heads.freeze(root, source)
    rows = collect(root, source, "teacher", workers)
    windows = cal.prepare(source, "teacher")
    prior = json.loads((source / "prior.json").read_text())
    weights = {}
    for role in ROLES:
        samples = [r for r in rows if r["role"] == role]
        matrix = np.mean(
            list(replay(prior, cal.selection(source)["kernel"], windows, role)), axis=0
        )
        weights[role] = learn(matrix, samples)
    cal.pin(root / "rank_weights.json", weights)
    lock(root, create=True)
    print(weights)


def diagnostics(root, source, weights, held):
    prior = json.loads((source / "prior.json").read_text())
    metrics = []
    for split, rows in (
        ("teacher", json.loads((root / "teacher_swaps.json").read_text())),
        ("validation", held),
    ):
        windows = cal.prepare(source, split)
        for role in ROLES:
            sample = [e for e in rows if e["role"] == role]
            kernel = cal.selection(source)["kernel"]
            matrices = {
                key: np.mean(
                    list(replay(prior, kernel, windows, role, permute=permute)), axis=0
                )
                for key, permute in (("crps", False), ("permuted_crps", True))
            }
            for name, w in {"prompt": None, "v5_local": LOCAL, **weights[role]}.items():
                metrics.append(
                    {
                        "split": split,
                        "role": role,
                        "method": name,
                        **score(sample, w),
                        **{
                            key: None if w is None else float(w @ matrix @ w)
                            for key, matrix in matrices.items()
                        },
                    }
                )
    cal.write(root / "ranking.csv", metrics)


def replay_regression(root, source, workers, weights):
    """Revisit the V5 regression after ranking, with the same split actor."""
    stage = "rank_handoff"
    names = ("split_ppo", "pair_reward")

    def configure(ds, scenario, name, index):
        if ds != handoff.REGRESSION or scenario != sim.PD:
            return None
        cfg = heads.gate(
            source, scenario, True, heads.path(root, "split_ppo", scenario)
        )
        cfg["phase_gate"]["audit_pd_times"] = True
        if name != "split_ppo":
            cfg["phase_gate"]["rank_weights"] = weights["decode"][name]
        return cfg

    heads.run_grid(root, source, stage, "validation", names, configure, workers)
    rows = []
    for line in (root / stage / "lanes.jsonl").read_text().splitlines():
        entry = json.loads(line)
        ds, _, _, _, name = entry["key"]
        rec = entry["lanes"]["0"][1]
        folder = "heads_eval" if name == "split_ppo" else "rank_eval"
        original = next(
            r
            for r in map(
                json.loads, (root / folder / "lanes.jsonl").read_text().splitlines()
            )
            if r["key"] == entry["key"]
        )
        if rec["metrics"] != original["lanes"]["0"][1]["metrics"]:
            raise ValueError("handoff replay changed validation metrics")
        rows.append({"dataset": ds, "method": name, **handoff.verified_times(rec)})
    cal.write(root / "rank_paths.csv", rows)


def validate(root, source, workers):
    lock(root)
    heads.freeze(root, source)
    weights = json.loads((root / "rank_weights.json").read_text())
    held = collect(root, source, "validation", workers)
    diagnostics(root, source, weights, held)

    def configure(ds, scenario, name, index):
        cfg = heads.gate(
            source, scenario, True, heads.path(root, "split_ppo", scenario)
        )
        role = "decode" if scenario == sim.PD else "colocated"
        cfg["phase_gate"]["rank_weights"] = weights[role][name]
        return cfg

    heads.run_grid(root, source, "rank_eval", "validation", METHODS, configure, workers)
    lock(root)
    report.summarize(root, source, "rank", METHODS, COMPARISONS)
    replay_regression(root, source, workers, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=cal.ROOT)
    p.add_argument("--root", type=Path, default=heads.ROOT)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    fit(args.root.resolve(), args.source.resolve(), args.workers)
    validate(args.root.resolve(), args.source.resolve(), args.workers)
