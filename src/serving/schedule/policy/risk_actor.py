"""Joint first and second dispatch pressure for a single P admission decision."""

import numpy as np

from . import delay_actor as delay
from .release_actor import turnover


def features(obs, profile, coef):
    base = delay.features(obs, profile, coef)
    mix = delay._mix(profile["decode"])
    _, queued, reserved, blocked = obs["pressure"]
    demand = round(4 * (queued + reserved)) + int(blocked)
    prompt, backlog = obs["prompt"], obs["backlog"]
    ages = obs["ages"]
    extra = []
    for i, held in enumerate([(), *delay.caps(obs)]):
        # At the second dispatch count both sets of admissions, ignoring
        # completions of newly released work. This bounds pressure conservatively.
        second = [prompt[k] for k in held] + backlog
        span = base[i, 11]
        gap = delay.duration(second[:4], coef) if second else 0.0
        first = len(prompt) - len(held) + demand
        _, shortage, risk = turnover(mix, ages, span / 1000, first)
        free, next_short, next_risk = turnover(
            mix, ages, (span + gap) / 1000, first + min(4, len(second))
        )
        if i == 0:
            normal = (shortage, risk, next_short, next_risk)
        # Difference at the two potential handoff times, plus new work
        # spilling to a third batch and age of the oldest deferred request.
        extra.append(
            [
                normal[0] - shortage,
                normal[1] - risk,
                normal[2] - next_short,
                normal[3] - next_risk,
                free,
                gap,
                max(0, len(second) - 4) - max(0, len(backlog) - 4),
                max((obs["wait"][k] * 1000 + span for k in held), default=0.0),
            ]
        )
    return np.column_stack((base, extra))


def select(obs, profile, model):
    x = features(obs, profile, model["coef"])
    return proposal(x, model)[0]


def proposal(x, model):
    """Subtract the value of waiting or never intervening, whichever is larger."""
    values = delay.scores(x, model)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite risk scores")
    advantages = values - max(0.0, values[0]) - model["margin"]
    best = 1 + int(advantages[1:].argmax())
    return (best if advantages[best] > 0 else 0), advantages


def agree(a, b, config):
    """Choose a discrete proposal. A disagreement can retire both proposers."""
    n, left = a
    m, right = b
    if not (n or m):
        return 0, False
    if config["unanimous"]:
        return (n if n == m else 0), True
    candidates = sorted({n, m} - {0})

    # Different penalty for a missed intervention and an excessive intervention.
    def value(i):
        return (left[i] + right[i]) / 2 - config["penalty"] * abs(
            left[i] - right[i]
        ) / 2

    pick = max(candidates, key=value)
    return (pick if value(pick) > config["floor"] else 0), True


def committee(obs, profile, model):
    if obs["retired"]:
        return 0, False
    base, risk = model["models"]
    x = features(obs, profile, risk["coef"])
    if base["coef"] != risk["coef"]:
        raise ValueError("incompatible P forecasts")
    return agree(proposal(x[:, :30], base), proposal(x, risk), model["config"])
