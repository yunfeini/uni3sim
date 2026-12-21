"""Small phase-specific log-linear policy with queue and peer interactions."""

import numpy as np

ACTIONS = 6
CONTEXT = 8


def features(x, role):
    pre = role == "prefill"
    cost = x[:, 0 if pre else 1]
    age = x[:, 3]
    other = x[:, 0] if not pre else x[:, 4]
    actions = np.column_stack(
        (-cost, age, -x[:, 5], x[:, 6], np.log1p(x[:, 27]), -other)
    )
    # All statistics refer to the candidates currently visible to the pool.
    peer = x[0, 9:13] if pre else x[0, 10:15]
    hist = x[0, 15:27]
    context = np.array(
        [
            1.0,
            cost.mean(),
            cost.std(),
            cost.max() - np.median(cost),
            np.log1p(len(cost)) / 3,
            np.tanh(peer.sum() / 3),
            np.tanh(age.max()),
            hist[-1] - hist[6],
        ]
    )
    if not np.isfinite(actions).all() or not np.isfinite(context).all():
        raise ValueError("invalid queue observations")
    return (actions[:, :, None] * context).reshape(len(x), -1)


def scores(x, model):
    return features(x, model["role"]) @ np.asarray(model["context_rank"])


def risk_scores(x, model):
    from .neural_rank import DIM, forward

    net = model["risk"]
    f = features(x, model["role"])
    h = np.tanh(f @ np.asarray(net["0.weight"]).T + net["0.bias"])
    preference = np.tanh(h @ np.asarray(net["2.weight"]).T)
    score, value = forward(x[:, :DIM], model)
    if "delay" in model:
        score = score + model.get("delay_scale", 1.0) * delay_scores(x, model["delay"])
    return score + preference @ np.asarray(model["mix"]), value


def delay_features(x):
    """Prompt cost, age, prior displacements and live peer state before selection."""
    cost = x[:, 0]
    age = x[:, 3]
    skips = np.log1p(x[:, 27])
    pressure = np.tanh(x[:, 9:13].sum(axis=1) / 3)
    return np.column_stack(
        (
            cost - cost.mean(),
            age - age.mean(),
            skips,
            age * cost,
            skips * cost,
            skips * pressure,
            x[:, 5],
            x[:, 6],
            x[:, 4],
            np.full(len(cost), cost.std()),
            np.full(len(cost), np.log1p(len(x)) / 3),
            pressure,
        )
    )


def delay_scores(x, net):
    h = np.tanh(delay_features(x) @ np.asarray(net["0.weight"]).T + net["0.bias"])
    return np.tanh(h @ np.asarray(net["2.weight"]).T)[:, 0]
