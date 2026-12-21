"""Estimate the queue cost of each legal prefill split before acting."""

import numpy as np

from .gauss8_np import Gauss8Mixture
from .release_actor import TOKEN_S, turnover
from .subset_actor import caps


def basis(x):
    total = sum(x)
    return [1.0, total, max(0, 150 - total), sum(v * v for v in x) / 1000.0]


def duration(x, coef):
    """Milliseconds for one native P batch, including the small-batch floor."""
    return max(0.001, float(np.dot(basis(x), coef))) if x else 0.0


def schedule(x, backlog, held, coef):
    # Held requests return ahead of the still-unmaterialized FIFO suffix.
    ids = [i for i in range(len(x)) if i not in held]
    lengths = x + backlog
    rest = [*held, *range(len(x), len(lengths))]
    start = np.zeros(len(lengths))
    end = np.zeros_like(start)
    clock = 0.0
    for batch in [ids, *[rest[k : k + 4] for k in range(0, len(rest), 4)]]:
        start[batch] = clock
        clock += duration([lengths[i] for i in batch], coef)
        end[batch] = clock
    return start, end


def _mix(p):
    return Gauss8Mixture(p["means"], p["variances"], p["weights"])


def features(obs, profile, coef):
    x = obs["prompt"]
    backlog = obs["backlog"]
    ages = obs["ages"]
    running, queued, reserved, blocked = obs["pressure"]
    if len(ages) != round(4 * running) or len(x) not in (2, 3, 4):
        raise ValueError("invalid delay observation")
    px, dy = _mix(profile["prefill"]), _mix(profile["decode"])
    q = profile["decode"]["log_q"]
    u = [1 - px.survival(v) for v in x + backlog]
    service = (
        (np.exp(np.interp(u, [0.25, 0.5, 0.9, 0.95, 0.99, 0.999], q)) - 1).clip(0)
        * TOKEN_S
        * 1000
    )
    # Project the four decode servers. Outstanding transfers consume capacity
    # before this dispatch. Unknown queued work uses the historical median.
    slots = [0.0] * (4 - len(ages))
    median = max(0.0, np.exp(q[1]) - 1) * TOKEN_S * 1000
    for age in ages:
        a = 1 + int(age / TOKEN_S)
        slots.append(
            dy.conditional_remaining_tokens(a) * TOKEN_S * 1000
            if dy.survival(a) > 1e-8
            else median
        )
    extra = round(4 * (queued + reserved)) + int(blocked)
    for _ in range(extra):
        slots[int(np.argmin(slots))] += median
    width = len(x)
    age_ms = np.r_[1000 * np.asarray(obs["wait"]), np.zeros(len(backlog))]
    result = []
    for held in [(), *caps(obs)]:
        start, end = schedule(x, backlog, held, coef)
        avail = slots.copy()
        done = end.copy()
        for i in np.argsort(end, kind="stable"):
            if service[i] > 0:
                j = int(np.argmin(avail))
                done[i] = avail[j] = max(end[i], avail[j]) + service[i]
        n = len(held)
        span = min(end)
        _, shortage, prob = turnover(dy, ages, span / 1000, width - n + extra)
        if not n:
            base_start, base_end, base_done = start, end, done
            base_shortage = shortage
            scale = max(1.0, span)
        wait = start - base_start
        delta = done - base_done
        p = end - base_end
        total = delta.sum() / 12
        slow = max(done + age_ms) - max(base_done + age_ms)
        busy = max(done) - max(base_done)
        admitted = [i for i in range(width) if i not in held]
        # Sum of changes / 12 is a contribution to the fixed cohort mean.
        result.append(
            [
                total,
                slow,
                busy,
                wait[:width].sum() / 12,
                wait[width:].sum() / 12,
                p[admitted].sum() / 12,
                p[list(held)].sum() / 12,
                p[width:].sum() / 12,
                delta[:width][list(held)].sum() / 12,
                delta[width:].sum() / 12,
                (delta - p).sum() / 12,
                span,
                base_shortage - shortage,
                prob,
                max(0, len(backlog) + n - 4),
                n / width,
                len(backlog),
                scale,
                median,
                running,
                queued,
                reserved,
                blocked,
                obs["index"],
                max(age_ms),
                np.max(x) / np.mean(x),
                q[4] - q[1],
                np.mean(service[:width]),
                width,
                obs["elapsed"] * 1000,
            ]
        )
    out = np.array(result)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite delay forecast")
    return out


def advantage(x, tail, wait):
    # A conservative price for waiting even if D service hides it.
    return (
        -(
            x[:, 0]
            + tail * np.maximum(x[:, 1], x[:, 2])
            + wait * np.maximum(0, x[:, 3] + x[:, 4])
        )
        / x[:, 17]
    )


def scores(x, model):
    if model["stage"] == "delay":
        return advantage(x, model["tail"], model["wait"])
    z = np.clip((x - model["center"]) / model["scale"], -4, 4)
    out = np.tanh(z @ model["w1"] + model["b1"]) @ model["w2"] + model["b2"]
    return out[:, 0]


def select(obs, profile, model):
    x = features(obs, profile, model["coef"])
    values = scores(x, model)
    if not np.isfinite(values).all():
        raise ValueError("bad delay scores")
    n = int(values[1:].argmax()) + 1
    return n if values[n] > max(0.0, values[0]) + model["margin"] else 0
