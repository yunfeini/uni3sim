"""An optimal stopping experiment. WAIT dispatches normally, preserving the budget."""

import numpy as np

from .gauss8_np import Gauss8Mixture
from .subset_actor import caps


def dispatch(gate, controller, scheduler):
    if scheduler.running or not 2 <= len(scheduler.waiting) <= 4:
        return ()
    if gate.feedback is None or controller.k != 4:
        raise ValueError("wait requires K=4 and downstream feedback")
    window = controller.windows_finalized
    last = gate.subset_events[-1] if gate.subset_events else None
    prior = last if last and last["window"] == window else None
    if gate.joint is not None and gate.joint.signal and gate.joint.signal[0] == window:
        return ()
    if prior and prior["held"]:
        return ()
    idx = prior["index"] + 1 if prior else 0
    rows = sorted(
        (r.arrival_time, r.request_id, controller._input_tokens(r))
        for r in scheduler.waiting
    )
    obs = {
        "prompt": [r[2] for r in rows],
        "wait": [round(max(0.0, controller.now - r[0]), 8) for r in rows],
        "pressure": list(gate.feedback),
        "index": idx,
        "elapsed": round(controller.now - window * controller.window_sec, 8),
        "previous": prior["obs"]["pressure"] if prior else [0.0] * 4,
    }
    cfg = gate.admission["wait"]
    kind = cfg.get("model", {}).get("kind")
    if kind in ("release_v15", "delay_v16", "gated_v16", "risk_v17", "committee_v17"):
        obs.update(ages=gate.decode_ages, backlog=gate.prefill_backlog)
    if kind == "committee_v17":
        obs["retired"] = bool(
            prior and (prior["obs"]["retired"] or prior["obs"]["offered"])
        )
        from .risk_actor import committee

        action, obs["offered"] = committee(obs, cfg["profile"], cfg["model"])
        logp = None
    if kind == "gated_v16":
        # A declined first offer consumes the budget, just like an acceptance.
        obs["retired"] = bool(
            prior and (prior["obs"]["retired"] or prior["obs"]["offers"])
        )
        obs["offers"] = [] if obs["retired"] else offers(obs, **cfg)
    if "plans" in cfg:
        target, count = cfg["plans"][window]
        action = count if target == idx else 0
    elif kind != "committee_v17":
        action, logp = decide(obs, window=window, **cfg)
    extra = {}
    if gate.joint is not None:
        proposed = action
        action = gate.joint.offer(obs, cfg["profile"], proposed, window, controller.now)
        extra = {"proposal": proposed, "arm": gate.joint.signal[1] if proposed else None}
    if not 0 <= action < len(rows):
        raise ValueError("invalid deferral count")
    ids = [r[1] for r in rows]
    held = [ids[i] for i in caps(obs)[action - 1]] if action else []
    gate.subset_events.append(
        {
            "window": window,
            "t": controller.now,
            "obs": obs,
            "index": idx,
            "candidates": ids,
            "held": held,
            "action": action,
            **extra,
            "logp": logp if "plans" not in cfg else None,
        }
    )
    return held


def features(obs, profile):
    """Current queue only. The event ordinal counts past opportunities."""
    x = np.array(obs["prompt"], float)
    if len(x) not in (2, 3, 4) or np.any(x <= 0):
        raise ValueError("unsupported candidate set")
    age = np.array(obs["wait"])
    qx, qy = [np.array(profile[r]["log_q"]) for r in ("prefill", "decode")]
    g = profile["prefill"]
    mix = Gauss8Mixture(g["means"], g["variances"], g["weights"])
    u = [1 - mix.survival(v) for v in x]
    y = np.exp(np.interp(u, [0.25, 0.5, 0.9, 0.95, 0.99, 0.999], qy))
    running, queued, reserved, blocked = obs["pressure"]
    old = obs["previous"]
    span = x.sum() / 30000.0
    shared = [
        len(x) / 4,
        np.log(span),
        np.log(x.max() / x.min()),
        np.log1p(age.max() * 1000),
        np.log1p(age.mean() / span),
        np.log1p(obs["elapsed"] * 1000),
        obs["index"],
        running,
        queued,
        reserved,
        blocked,
        running - old[0],
        queued - old[1],
        qx[1],
        qx[4] - qx[1],
        qy[1],
        qy[4] - qy[1],
        np.log(0.0046 * y.mean() / span),
    ]
    out = []
    for held in [(), *caps(obs)]:
        mask = np.ones(len(x), bool)
        mask[list(held)] = False
        mass = x[mask].sum() / x.sum()
        out.append(
            [
                *shared,
                float(not held),
                mask.mean(),
                mass,
                mass - mask.mean(),
                y[mask].sum() / y.sum(),
                x[mask].max() / x.max(),
                float(age[mask].mean() - age.mean()) / span,
                max(0.0, running + queued + reserved + mask.sum() / 4 - 1),
            ]
        )
    z = np.array(out)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite wait features")
    return z


def predict(obs, profile, model):
    z = np.clip((features(obs, profile) - model["center"]) / model["scale"], -4, 4)
    h = np.tanh(z @ model["w1"] + model["b1"])
    return h @ model["w2"] + model["b2"]


def offers(obs, profile, model):
    return [n for expert in model["experts"] if (n := decide(obs, profile, expert)[0])]


def decide(obs, profile, model, window=0, seed=None):
    if model.get("kind") == "gated_v16":
        from .delay_actor import features as project
        from .delay_actor import scores

        choices = [] if obs["retired"] else offers(obs, profile, model)
        if choices != obs["offers"]:
            raise ValueError("inconsistent proposal log")
        if not choices:
            return 0, None
        values = scores(project(obs, profile, model["coef"]), model)
        n = max(choices, key=lambda j: values[j])
        return (n if values[n] > 0 else 0), None
    if model.get("kind") == "committee_v17":
        from .risk_actor import committee

        action, offered = committee(obs, profile, model)
        if obs["offered"] != offered:
            raise ValueError("invalid first proposal record")
        return action, None
    if model.get("kind") == "risk_v17":
        from .risk_actor import select

        return select(obs, profile, model), None
    if model.get("kind") == "delay_v16":
        from .delay_actor import select

        return select(obs, profile, model), None
    if model.get("kind") == "release_v15":
        from .release_actor import select

        return select(obs, profile, model), None
    scores = predict(obs, profile, model)[:, 0]
    if seed is None:
        # A zero floor on continuation keeps the option to never intervene.
        if scores[1:].max() <= max(0.0, scores[0]) + model["margin"]:
            return 0, None
        return int(scores[1:].argmax()) + 1, None
    logits = (scores - scores.max()) / model["temperature"]
    prob = np.exp(logits)
    prob /= prob.sum()
    rng = np.random.default_rng([seed, window, obs["index"]])
    action = int(rng.choice(len(prob), p=prob))
    return action, float(np.log(prob[action]))
