"""Estimate decode turnover before each candidate prefill batch arrives."""

import numpy as np

from .gauss8_np import Gauss8Mixture
from .subset_actor import caps
from .wait_actor import features as base_features

TOKEN_S = 0.0046


def turnover(mix, ages, horizon, demand):
    # Conditional survival uses elapsed service only; actual output is hidden.
    dist = np.array([1.0])
    for age in ages:
        a = 1 + int(age / TOKEN_S)
        s = mix.survival(a)
        if s < 1e-8:
            # Beyond historical support, avoid assuming the slot will free.
            release = 0.0
        else:
            release = float(np.clip(1 - mix.survival(a + horizon / TOKEN_S) / s, 0, 1))
        dist = np.convolve(dist, [1 - release, release])
    free = 4 - len(ages) + np.arange(len(dist))
    shortage = np.maximum(demand - free, 0)
    return float(dist @ free), float(dist @ shortage), float(dist @ (shortage > 0))


def features(obs, profile, variant="full"):
    base = base_features(obs, profile)
    if variant == "base":
        return base
    x = np.array(obs["prompt"])
    backlog = obs["backlog"]
    running, queued, reserved, blocked = obs["pressure"]
    if len(obs["ages"]) != round(running * 4):
        raise ValueError("inconsistent live D occupancy")
    d = profile["decode"]
    mix = Gauss8Mixture(d["means"], d["variances"], d["weights"])
    data = []
    for held in [(), *caps(obs)]:
        mask = np.ones(len(x), bool)
        mask[list(held)] = False
        prompt = x[mask].sum()
        span = prompt / 30000.0 + 0.002
        demand = 4 * (queued + reserved) + int(mask.sum()) + int(blocked)
        free, expected, p = turnover(mix, obs["ages"], span, demand)
        if not held:
            baseline = expected
        n = len(held)
        next_batch = x[~mask].sum() + sum(backlog[: 4 - n])
        data.append(
            [
                len(backlog),
                np.log1p(sum(backlog)),
                max(len(backlog) + n - 4, 0),
                next_batch / x.sum(),
                n * next_batch / 30000.0,
                (x.sum() - prompt) * mask.sum() / 30000.0,
                len(backlog) * n,
                span,
                free,
                expected,
                p,
                baseline - expected,
            ]
        )
    return np.column_stack([base, data])


def evaluate(obs, profile, model):
    x = features(obs, profile, model["variant"])
    z = np.clip((x - model["center"]) / model["scale"], -4, 4)
    out = np.tanh(z @ model["w1"] + model["b1"]) @ model["w2"] + model["b2"]
    if not np.isfinite(out).all():
        raise ValueError("invalid release scores")
    return out


def choose(out, margin, risk):
    scores = out[:, 0].copy()
    probs = 1.0 / (1.0 + np.exp(-np.clip(out[:, -1], -40, 40)))
    scores[1:][probs[1:] > risk] = -np.inf
    scores[0] = max(scores[0], 0.0) + margin
    return int(np.argmax(scores))


def select(obs, profile, model):
    if "capacity" in model:
        return capacity(obs, features(obs, profile), model["capacity"])
    return choose(evaluate(obs, profile, model), model["margin"], model["risk"])


def capacity(obs, slots, config):
    """Limit spill and seek a smaller batch fitting the available D slots."""
    width = len(obs["prompt"])
    _, queued, _, blocked = obs["pressure"]
    if blocked or queued or width < config["min_width"]:
        return 0
    if bool(obs["backlog"]) and config["spill"] == "empty":
        return 0
    # Last columns are expected free, shortage, overflow probability and
    # shortage avoided vs the original batch.
    if slots[0, -2] < config["trigger"]:
        return 0
    options = []
    for n in range(1, width):
        if config["spill"] != "any" and len(obs["backlog"]) + n > 4:
            continue
        if slots[n, -2] > config["max_overflow"]:
            continue
        options.append((abs(width - n - config["admit"]), n))
    return min(options)[1] if options else 0
