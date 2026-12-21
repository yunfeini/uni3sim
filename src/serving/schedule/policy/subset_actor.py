"""Discrete prefill admission, using only information at a dispatch."""

from itertools import combinations

import numpy as np

if __package__:
    from .gauss8_np import Gauss8Mixture
else:
    from gauss8_np import Gauss8Mixture


def actions(members):
    return [s for n in range(1, len(members)) for s in combinations(members, n)]


def matrix(obs, profile, variant="full"):
    """Rows follow actions(range(n)). Never pass request IDs or trace targets."""
    x = np.asarray(obs["prompt"], float)
    age = np.asarray(obs["wait"], float)
    pressure = np.asarray(obs["pressure"], float)
    if (
        len(x) not in (3, 4)
        or age.shape != x.shape
        or pressure.shape != (4,)
        or np.any(x <= 0)
    ):
        raise ValueError("invalid admission state")
    if variant not in ("full", "local", "queue"):
        raise ValueError("unknown subset model")
    if variant == "full":
        qx, qy = (np.asarray(profile[r]["log_q"]) for r in ("prefill", "decode"))
        px = profile["prefill"]
        mix = Gauss8Mixture(px["means"], px["variances"], px["weights"])
        # ServeGen samples both marginals with a common rank. Clip outside the
        # 25th..99.9th percentiles rather than extrapolating extreme tails.
        rank = [1 - mix.survival(v) for v in x]
        y = np.exp(np.interp(rank, [0.25, 0.5, 0.9, 0.95, 0.99, 0.999], qy))
    scale = x.sum() / 30000
    rows = []
    for subset in actions(range(len(x))):
        h = np.zeros(len(x), bool)
        h[list(subset)] = True
        mass = x[h].sum() / x.sum()
        count = h.mean()
        edge = mass - count
        values = [
            len(x),
            np.log(scale),
            age.mean(),
            age.max(),
            np.log(x.max() / x.min()),
            count,
            count**2,
            mass,
            mass**2,
            edge,
            edge**2,
            x[h].max() / x.max(),
            x[~h].max() / x.max(),
            age[h].mean() - age[~h].mean(),
        ]
        if variant != "local":
            values.extend(pressure)
            values.extend(pressure * count)
            values.extend(pressure * edge)
        if variant == "full":
            d_share = y[h].sum() / y.sum()
            ratio = np.log((y.mean() * 0.0046) / scale)
            values.extend(
                [
                    qx[1],
                    qx[4] - qx[1],
                    qy[1],
                    qy[4] - qy[1],
                    d_share,
                    d_share - count,
                    ratio,
                    ratio * count,
                    ratio * edge,
                    d_share * pressure.sum(),
                    y[h].max() / y.max(),
                ]
            )
        rows.append(values)
    return np.array(rows)


def choose(options, pred, guard, margin):
    # Rows are the predicted reward difference and relative metric changes.
    if pred.shape != (len(options), 4) or not np.isfinite(pred).all():
        raise ValueError("invalid admission forecast")
    best = ()
    for action, (gain, _, p99, tps) in zip(options, pred, strict=True):
        if guard and (p99 > 1 or tps < -1):
            continue
        if gain > margin:
            best, margin = action, gain
    return best


def predict(x, model):
    z = np.clip((x - model["center"]) / model["scale"], -4, 4)
    return z @ model["weights"] + model["bias"]


def caps(obs):
    # Leave the shortest prefix intact. Resolve length ties in arrival order.
    x = obs["prompt"]
    order = sorted(range(len(x)), key=lambda i: (x[i], i))
    return [tuple(sorted(order[-i:])) for i in range(1, len(x))]


def candidates(obs, profile, variant):
    options = actions(range(len(obs["prompt"])))
    x = matrix(obs, profile, "full" if variant == "width" else variant)
    if variant == "width":
        keep = caps(obs)
        return keep, x[[options.index(k) for k in keep]]
    return options, x


def select(obs, profile, model):
    options, x = candidates(obs, profile, model["variant"])
    return choose(options, predict(x, model), model["guard"], model["margin"])
