"""Counterfactual batch features for the optional paired scheduling actor."""

import math

import numpy as np

ITEM_FEATURES = (
    "log_prompt",
    "log_pre",
    "log_response",
    "log_progress",
    "relative_cost",
    "uncertainty",
    "age",
    "arrival_rank",
    "cost_rank",
    "arrival_admit",
    "cost_admit",
)


def candidate_items(rows, order, free, now, estimator):
    """Encode observable queue members before dispatch, without request identities."""
    ranks = {row[1]: i for i, row in enumerate(order)}
    work = max(1e-8, sum(row[2] for row in rows))
    denom = max(1, len(rows) - 1)
    items = []
    for i, (arrival, rid, cost, pre, mean, _, prompt, progress) in enumerate(rows):
        cv = 0.0
        if estimator is not None:
            v, p = estimator.distribution(prompt, progress)
            cv = math.sqrt(float(p @ ((v - mean) ** 2))) / max(1.0, mean)
        j = ranks[rid]
        items.append(
            [
                math.log1p(prompt) / 9,
                math.log1p(pre) / 9,
                math.log1p(mean) / 8,
                math.log1p(progress) / 8,
                cost / work,
                math.tanh(cv),
                math.tanh(max(0.0, now - arrival) / work),
                i / denom,
                j / denom,
                float(i < free),
                float(j < free),
            ]
        )
    return items


BATCH_FEATURES = (
    "moved_fraction",
    "replaced_fraction",
    "prefix_saving",
    "batch_saving",
    "prompt_prefix",
    "age_deferred",
    "queue_cv",
    "response_cv",
    "log_work",
    "log_elapsed",
    "completion_fraction",
    "pressure_x_prefix",
    "blocked_x_prefix",
)


def batch_features(rows, order, free, now, estimator, pressure, completions):
    """Compare the full feasible prefixes, including reorderings of the same set."""
    n = min(len(rows), free)
    a, b = rows[:n], order[:n]
    costs = np.array([r[2] for r in rows])
    work = max(float(costs.sum()), 1e-8)
    prompt = max(sum(r[6] for r in rows), 1)
    prefix = sum((n - i) * (x[2] - y[2]) for i, (x, y) in enumerate(zip(a, b))) / (
        n * work
    )
    replaced = len({x[1] for x in a} - {x[1] for x in b})
    cv = []
    if estimator is not None:
        for r in rows:
            v, p = estimator.distribution(r[6], r[7])
            sigma = math.sqrt(max(0.0, float(p @ ((v - r[4]) ** 2))))
            cv.append(sigma / max(1.0, r[4]))
    return [
        sum(x[1] != y[1] for x, y in zip(a, b)) / n,
        replaced / n,
        prefix,
        sum(x[2] - y[2] for x, y in zip(a, b)) / work,
        sum((n - i) * (x[6] - y[6]) for i, (x, y) in enumerate(zip(a, b)))
        / (n * prompt),
        math.tanh(sum(y[0] - x[0] for x, y in zip(a, b)) / work),
        float(costs.std()) * len(rows) / work,
        float(np.mean(cv)) if cv else 0.0,
        math.log1p(1000 * work) / 8,
        math.log1p(1000 * max(0.0, now)) / 8,
        completions / (completions + 8),
        sum(pressure[:3]) * prefix,
        pressure[3] * prefix,
    ]


class BatchPolicy:
    """NumPy counterpart of the role-specific residual actor, with no training imports."""

    def __init__(self, raw, features, role, seed=None):
        import io

        self.rng = None
        if seed is not None:
            self.rng = np.random.default_rng(
                [seed, ("prefill", "decode", "colocated").index(role)]
            )
        n = len(features)
        shapes = {
            "center": (n,),
            "scale": (n,),
            "mask": (n,),
            "direct.weight": (1, n),
            "direct.bias": (1,),
            "hidden.weight": (8, n),
            "hidden.bias": (8,),
            "out.weight": (1, 8),
        }
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if (
                tuple(data["features"]) != features
                or data["role"].item() != role
                or tuple(data["actions"]) != ("arrival", "shortest")
            ):
                raise ValueError("wrong batch policy schema")
            self.params = {k: data[k] for k in shapes}
        if any(
            a.shape != shapes[k] or not np.isfinite(a).all()
            for k, a in self.params.items()
        ) or np.any(self.params["scale"] <= 0):
            raise ValueError("invalid batch policy tensors")

    def logit(self, features):
        p = self.params
        x = (
            np.clip(
                (np.asarray(features, dtype=np.float64) - p["center"]) / p["scale"],
                -3,
                3,
            )
            * p["mask"]
        )
        hidden = np.tanh(p["hidden.weight"] @ x + p["hidden.bias"])
        return (
            p["direct.weight"] @ x + p["direct.bias"] + p["out.weight"] @ hidden
        ).item()

    def __call__(self, features):
        z = self.logit(features)
        action = int(
            z > 0
            if self.rng is None
            else self.rng.random() < np.exp(-np.logaddexp(0.0, -z))
        )
        return action, -float(np.logaddexp(0.0, -z if action else z))
