"""Feasible admission alternatives with a common native reference."""

import numpy as np


def options(x, free, role, budget):
    x = np.asarray(x)
    if not 0 < free < len(x) or (budget is not None and budget <= 0):
        raise ValueError("invalid set capacity")
    cost = x[:, 0 if role == "prefill" else 1]

    def cut(order):
        result = []
        remaining = budget
        for i in order[:free]:
            result.append(int(i))
            if remaining is not None:
                remaining -= round(np.expm1(8 * x[i, 0]))
                if remaining <= 0:
                    break
        return result

    order = list(range(len(x)))
    native = cut(order)
    swap = order.copy()
    j = len(native)
    swap[j - 1], swap[j] = swap[j], swap[j - 1]
    choices = {"native": native}
    for name, alt in (
        ("short", cut(np.argsort(cost, kind="stable"))),
        ("swap", cut(swap)),
    ):
        if all(set(alt) != set(v) for v in choices.values()):
            choices[name] = alt
    return choices


def features(x, choices, role, context):
    x = np.asarray(x)

    def summary(ids):
        a = x[ids][:, [0, 1, 3, 5, 27]]
        return np.r_[a.mean(0), a.max(0), len(ids) / 8]

    origin = summary(choices["native"])
    return np.stack(
        [
            np.r_[
                context,
                float(role == "prefill"),
                np.log1p(len(x)),
                x[0, 9:15],
                origin,
                summary(ids) - origin,
                float(name == "short"),
            ]
            for name, ids in choices.items()
        ]
    )


def constrained(x, free, model):
    x = np.asarray(x)
    menu = options(x, free, model["role"], model.get("budget"))
    if model.get("protect_skipped"):
        protected = {
            i
            for i in menu["native"]
            if x[i, 27] >= 1 or x[i, 3] >= model.get("age_limit", np.inf)
        }
        menu = {key: ids for key, ids in menu.items() if protected.issubset(ids)}
    return menu


def choose(x, free, model, rng):
    menu = constrained(x, free, model)
    net = model["set_actor"]
    f = features(x, menu, model["role"], net["context"])
    h = np.tanh(f @ np.asarray(net["0.weight"]).T + net["0.bias"])
    v = h @ np.asarray(net["2.weight"]).T + net["2.bias"]
    v = v - v[0]
    scores = v @ np.asarray(net.get("mix", [0.35, 0.45, 0.2]))
    prob = np.exp(scores - scores.max())
    prob /= prob.sum()
    idx = int(np.argmax(scores) if rng is None else rng.choice(len(menu), p=prob))
    chosen = list(menu.values())[idx]
    return {
        "selected": chosen,
        "logp": float(np.log(prob[idx])),
        "value": float(scores[idx]),
        "action": int(idx != 0),
        "set_index": idx,
    }


def admission_limit(actor, feedback, queue, now, k):
    """Throttle one empty-P dispatch under D pressure, then restore full capacity."""
    if getattr(actor, "cooldown34", False):
        actor.cooldown34 = False
        return k
    if (
        not feedback
        or len(queue) <= max(1, k // 2)
        or (sum(feedback[:3]) < 1 and not feedback[3])
    ):
        return k
    if any(
        now - r.arrival_time_s >= 0.25 or actor.skips.get(r.request_id, 0)
        for r in queue
    ):
        return k
    actor.cooldown34 = True
    return max(1, k // 2)
