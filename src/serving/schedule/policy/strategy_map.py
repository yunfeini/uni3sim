"""Choose one decode exchange rule on the first conflict of a window."""

import numpy as np

from .gauss8_np import fit_gauss8, mixture_log_quantiles

MENU = ("UB", "renew", "clear", "cap", "veto")
LEVELS = (0.25, 0.50, 0.90, 0.95, 0.99, 0.999)
LIMIT = 96


def append_window(history, completed):
    # Store whole cohorts in canonical order. For a partially retained
    # cohort, evenly sample ranks instead of retaining only large prompts.
    batch = sorted(completed)
    space = LIMIT
    kept = []
    for g in [batch, *reversed(history)]:
        if not space:
            break
        if not g:
            continue
        if len(g) > space:
            g = [g[int((i + 0.5) * len(g) / space)] for i in range(space)]
        kept.append(g)
        space -= len(g)
    return list(reversed(kept))


def rolling(history, prior):
    pairs = [p for g in history for p in g]
    if len(pairs) < 8:
        return prior
    result = {}
    for side, col in zip(("prefill", "decode"), np.asarray(pairs).T, strict=True):
        mix = fit_gauss8(col, free_weights=True)
        result[side] = {
            "log_q": mixture_log_quantiles(
                mix.means, mix.variances, mix.weights, LEVELS
            ).tolist()
        }
    return result


def features(obs, profile, context):
    kv = obs["kv"]
    p = profile["prefill"]["log_q"]
    d = profile["decode"]["log_q"]
    state = [
        np.log1p(kv["pending"]),
        np.log1p(1000 * kv["oldest"]),
        np.log1p(kv["prefill"]),
        np.log1p(kv["prompt"]),
        np.log1p(obs["waiting"] - obs["free"]),
        np.log1p(sum(obs["running"])),
        np.log1p(1000 * obs["gap"]),
        obs["confidence"],
    ]
    shape = [p[1], p[2] - p[1], p[4] - p[2], d[1], d[2] - d[1], d[4] - d[2]]
    z = {"queue": state, "profile": shape, "joint": state + shape}[context]
    if not np.isfinite(z).all():
        raise ValueError("nonfinite routing features")
    return np.asarray(z)


def design(x, model):
    return np.r_[1.0, np.clip((x - model["mu"]) / model["sd"], -3, 3) / np.sqrt(len(x))]


def route(obs, profile, model):
    x = features(obs, profile, model["context"])
    values = design(x, model) @ np.asarray(model["weights"])
    menu = (*MENU, "Roll") if "rolling_lower" in model else MENU
    if values.shape != (len(menu),) or not np.isfinite(values).all():
        raise ValueError("invalid upper actor")
    values[0] += model["margin"]
    return menu[int(np.argmax(values))]
