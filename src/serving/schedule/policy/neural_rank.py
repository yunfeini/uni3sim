"""Causal request scoring and Plackett-Luce admission for PD decode."""

import numpy as np

from . import strategy_map

DIM = 7 + 8 + 12


def features(candidate, index, free, waiting, running, kv, profile):
    """Identical transforms for a partial teacher pair and a live full set."""
    prompt, remaining, support, age, tail = candidate
    ctx = [
        free / 4,
        np.log1p(waiting - free),
        np.log1p(sum(running)) / 5,
        np.log1p(kv["pending"]) / 3,
        np.log1p(1000 * kv["oldest"]) / 5,
        kv["copying"] / 4,
        np.log1p(kv["prefill"]) / 3,
        np.log1p(kv["prompt"]) / 8,
    ]
    quantiles = [
        q / 5 for side in ("prefill", "decode") for q in profile[side]["log_q"]
    ]
    x = np.array(
        [
            np.log(prompt) / 6,
            np.log(remaining) / 4,
            support,
            np.log1p(1000 * age) / 4,
            np.log(tail) / 5,
            index / (waiting - 1),
            float(index < free),
            *ctx,
            *quantiles,
        ]
    )
    if x.shape != (DIM,) or not np.isfinite(x).all():
        raise ValueError("invalid request or workload features")
    return x


def forward(x, model):
    for key in ("encoder", "hidden", "head"):
        x = x @ np.asarray(model[key + ".weight"]).T + np.asarray(model[key + ".bias"])
        if key != "head":
            x = np.tanh(x)
    return x[:, 0], float(x[:, 1].mean())


def sample(logits, free, rng=None):
    if not 0 < free < len(logits) or not np.isfinite(logits).all():
        raise ValueError("invalid admission")
    ids = list(range(len(logits)))
    order = []
    logp = 0.0
    for _ in range(free):
        scores = logits[ids]
        weights = np.exp(scores - scores.max())
        probs = weights / weights.sum()
        j = int(np.argmax(scores) if rng is None else rng.choice(len(ids), p=probs))
        order.append(ids.pop(j))
        logp += float(np.log(probs[j]))
    return order, logp


def remaining_features(x, ids, budget, remaining):
    """Native position, normalized rank and marginal prompt pressure."""
    local = x[ids]
    if budget is None:
        pressure = np.zeros(len(ids))
    else:
        sizes = np.rint(np.expm1(8 * local[:, 0]))
        pressure = -sizes / remaining
    return np.column_stack((local[:, 6], local[:, 5], pressure))


def prefix_sample(scores, x, free, model, rng):
    if not 0 < free < len(scores):
        raise ValueError("invalid candidate count")
    budget = model.get("budget")
    remaining = budget
    ids = list(range(len(scores)))
    order = []
    logp = 0.0
    for _ in range(free):
        features = remaining_features(x, ids, budget, remaining)
        logits = scores[ids] + features @ np.asarray(model["residual"])
        # Remaining capacity can shrink to a single token.
        if not np.isfinite(logits).all():
            raise ValueError("invalid prefix logits")
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        pos = int(np.argmax(logits) if rng is None else rng.choice(len(ids), p=prob))
        logp += float(np.log(prob[pos]))
        order.append(ids.pop(pos))
        if budget is not None:
            remaining -= round(np.expm1(8 * x[order[-1], 0]))
            if remaining <= 0:
                break
    return order, logp


def set_scores(x, attention):
    """Permutation-equivariant residual on candidate features and skip counts."""
    q, k, v = [np.tanh(x @ np.asarray(attention[name]).T) for name in ("q", "k", "v")]
    affinity = q @ k.T / np.sqrt(q.shape[1])
    weights = np.exp(affinity - affinity.max(1, keepdims=True))
    context = (weights / weights.sum(1, keepdims=True)) @ v
    return np.column_stack((v - context, v * context, x[:, -1])) @ np.asarray(
        attention["out"]
    )


def native_prefix(x, free, budget):
    if budget is None:
        return list(range(free))
    sizes = np.rint(np.expm1(8 * np.asarray(x)[:free, 0]))
    return list(range(int(np.sum(np.cumsum(sizes) - sizes < budget))))


def promote(x, original, index, budget, free):
    if index in original or not 0 <= index < len(x):
        raise ValueError("promotion must address a deferred candidate")
    order = [
        index,
        *original,
        *[i for i in range(len(x)) if i not in original and i != index],
    ][:free]
    sizes = np.rint(np.expm1(8 * np.asarray(x)[order, 0]))
    return order[: int(np.sum(np.cumsum(sizes) - sizes < budget))]


def decision(x, free, cfg, rng, *, forced=False):
    inputs = np.asarray(x)
    if "set_actor" in cfg["model"]:
        from .set_actor import choose

        return choose(inputs, free, cfg["model"], rng)
    if "risk" in cfg["model"]:
        from .context_rank import risk_scores

        scores, value = risk_scores(inputs, cfg["model"])
    elif "context_rank" in cfg["model"]:
        from .context_rank import scores as context_scores

        scores, value = context_scores(inputs, cfg["model"]), 0.0
    elif "attention" in cfg["model"]:
        if inputs.shape[1] != DIM + 1:
            raise ValueError("missing attention inputs")
        scores, value = forward(inputs[:, :DIM], cfg["model"])
        scores += set_scores(inputs, cfg["model"]["attention"])
        if rng is not None:
            # Keep downstream random draws aligned across variable prefix lengths.
            rng = np.random.default_rng(rng.integers(2**62))
    elif "defer_price" in cfg["model"]:
        if inputs.shape[1] != DIM + 1:
            raise ValueError("missing deferral history")
        scores, value = forward(inputs[:, :DIM], cfg["model"])
        scores += cfg["model"]["defer_price"] * inputs[:, DIM]
    else:
        scores, value = forward(inputs, cfg["model"])
    if forced:
        if cfg["model"].get("control_window") is None or (
            rng is None and not cfg["model"].get("teacher_probe")
        ):
            raise ValueError("counterfactual only supported in paired training")
        if "probe_set" in cfg["model"]:
            from .set_actor import constrained

            model = cfg["model"]
            selected = constrained(inputs, free, model)[model["probe_set"]]
        elif "probe_front" in cfg["model"]:
            if rng is None or cfg["model"].get("role") != "prefill":
                raise ValueError("promotion requires a sampled P event")
            original, _ = prefix_sample(scores, inputs, free, cfg["model"], rng)
            selected = promote(
                inputs,
                original,
                cfg["model"]["probe_front"],
                cfg["model"]["budget"],
                free,
            )
        else:
            selected = native_prefix(inputs, free, cfg["model"].get("budget"))
        logp = 0.0
    elif "residual" in cfg["model"]:
        selected, logp = prefix_sample(scores, np.asarray(x), free, cfg["model"], rng)
    else:
        selected, logp = sample(scores, free, rng)
    return {
        "selected": selected,
        "logp": logp,
        "value": value,
        "action": int(set(selected) != set(range(len(selected)))),
    }


def verify(event, cfg, rng, *, prefill_budget=None):
    ids = event["candidates"]
    free = event["free"]
    local = cfg
    if (
        "attention" in cfg["model"]
        or "context_rank" in cfg["model"]
        or "risk" in cfg["model"]
    ) and "budget" in cfg["model"]:
        used = sum(n for rid, n in event["scheduled"].items() if rid not in ids)
        if (
            cfg["model"]["budget"] - used != event["available"]
            or event["available"] <= 0
        ):
            raise ValueError("inconsistent running token budget")
        local = dict(cfg, model=dict(cfg["model"], budget=event["available"]))
    expected = decision(event["x"], free, local, rng, forced=event.get("forced", False))
    if (
        len(ids) != len(set(ids))
        or len(ids) != len(event["x"])
        or any(
            not np.allclose(event[k], v, atol=1e-9, rtol=0) for k, v in expected.items()
        )
    ):
        raise ValueError("neural rank replay mismatch")
    selected = expected["selected"]
    if cfg["model"].get("budget") is not None:
        if prefill_budget is not None and cfg["model"]["budget"] != prefill_budget:
            raise ValueError("prefill budget mismatch")
    elif prefill_budget is not None:
        # Full-prompt, zero-prefix-hit P admission. Native chunking starts
        # exactly the prefix whose preceding prompts fit in the step.
        sizes = np.rint(np.expm1(8 * np.asarray(event["x"])[selected, 0]))
        selected = selected[: int(np.sum(np.cumsum(sizes) - sizes < prefill_budget))]
    if [ids[i] for i in selected] != [r for r in event["dispatch"] if r in ids]:
        raise ValueError("admission differs from native dispatch")
    return expected["action"]


def generator(cfg):
    return np.random.default_rng(cfg["sample_seed"]) if "sample_seed" in cfg else None


class NeuralRank:
    def __init__(self, cfg):
        if cfg.get("handoff") != "renew" or cfg["model"]["kind"] != "neural_rank":
            raise ValueError("neural ranker requires live handoff feedback")
        self.skips = {}
        self.cfg = cfg
        self.rng = generator(cfg)
        self.feedback = None
        self.history = []
        self.current = []
        self.profile = None

    def boundary(self, estimator):
        self.history = strategy_map.append_window(self.history, self.current)
        self.current = []
        self.profile = None

    def decide(self, gate, controller, rows, free, running):
        if not 0 < free < len(rows):
            return
        now = controller.now
        if self.feedback is None or self.feedback["now"] != now:
            raise ValueError("stale neural rank feedback")
        if self.profile is None:
            self.profile = strategy_map.rolling(self.history, self.cfg["profile"])
        progress = [
            max(0, int(r.num_computed_tokens or 0) - controller._input_tokens(r))
            for r in running
        ]
        x = []
        for i, row in enumerate(rows):
            values, p = gate.estimator.distribution(row[6], row[7])
            idx = np.argsort(values)
            tail = values[idx[np.searchsorted(p[idx].cumsum(), 0.95)]]
            candidate = [row[6], row[4], row[5], max(0.0, now - row[0]), tail]
            x.append(
                features(
                    candidate, i, free, len(rows), progress, self.feedback, self.profile
                ).tolist()
            )
        self.admit(gate, controller, rows, free, x, self.feedback.copy())

    def admit(self, gate, controller, rows, free, x, feedback, available=None):
        ids = [r[1] for r in rows]
        model = self.cfg["model"]
        if "attention" in model or "context_rank" in model or "risk" in model:
            for item, rid in zip(x, ids, strict=True):
                item.append(self.skips.get(rid, 0))
        forced = controller.windows_finalized == model.get("control_window") and (
            sum(e["window"] == controller.windows_finalized for e in gate.history)
            == model.get("control_ordinal", 0)
        )
        local = (
            self.cfg
            if available is None
            else dict(self.cfg, model=dict(model, budget=available))
        )
        result = decision(x, free, local, self.rng, forced=forced)
        if available is not None:
            result["available"] = available
        if "attention" in model or "context_rank" in model or "risk" in model:
            result["forced"] = forced
            update_skips(self.skips, ids, result["selected"])
        new = result["selected"]
        order = new + [i for i in range(len(rows)) if i not in new]
        gate.ranks = {ids[j]: i for i, j in enumerate(order)}
        gate.history.append(
            dict(
                window=controller.windows_finalized,
                t=controller.now,
                free=free,
                kv=feedback,
                candidates=ids,
                x=x,
                **result,
            )
        )
        gate.events += 1
        gate.reorders += result["action"]
        gate.counts["swap" if result["action"] else "arrival"] += 1


def role_config(cfg, role):
    if cfg["model"]["kind"] != "dual_rank":
        return cfg
    local = dict(cfg, model=cfg["model"][role])
    if "sample_seed" in local and role == "prefill":
        local["sample_seed"] += 1000000
    return local


def update_skips(history, ids, selected):
    # Only a displacement from the executable native prefix incurs debt.
    for i in set(range(len(selected))) - set(selected):
        history[ids[i]] = 1 + history.get(ids[i], 0)
    for i in selected:
        history.pop(ids[i], None)


class PrefillRank(NeuralRank):
    def select_prefix(self, gate, controller, queue, capacity):
        if len(queue) <= capacity:
            return
        rows = [(r.arrival_time_s, r.request_id, None, r.input_tokens) for r in queue]
        self.decide(gate, controller, rows, capacity, ())
        chosen = gate.history[-1]["selected"]
        batch = list(queue)
        queue.clear()
        queue.extend(batch[i] for i in chosen)
        queue.extend(r for i, r in enumerate(batch) if i not in chosen)
        gate.opportunities += 1

    def decide(self, gate, controller, rows, free, running):
        if not 0 < free < len(rows):
            return
        if gate.feedback is None:
            raise ValueError("missing live decode pressure")
        now = controller.now
        sizes = np.log1p([row[3] for row in rows]) / 8
        ages = np.log1p([1000 * max(0, now - row[0]) for row in rows]) / 5
        ctx = [
            free / 4,
            np.log1p(len(rows) - free),
            *gate.feedback,
            sizes.mean(),
            sizes.std(),
        ]
        profile = [
            q / 5
            for side in ("prefill", "decode")
            for q in self.cfg["profile"][side]["log_q"]
        ]
        x = [
            [
                sizes[i],
                sizes[i] - sizes.mean(),
                ages[i] - ages.mean(),
                ages[i],
                sizes[i] * gate.feedback[1],
                i / (len(rows) - 1),
                float(i < free),
                *ctx,
                *profile,
            ]
            for i in range(len(rows))
        ]
        track = "defer_price" in self.cfg["model"]
        if track:
            for candidate, row in zip(x, rows, strict=True):
                candidate.append(self.skips.get(row[1], 0))
        available = None
        if (
            "attention" in self.cfg["model"]
            or "context_rank" in self.cfg["model"]
            or "risk" in self.cfg["model"]
        ):
            running_cost = sum(
                max(0, controller._input_tokens(r) - int(r.num_computed_tokens or 0))
                for r in running
            )
            available = self.cfg["model"]["budget"] - running_cost
            if available <= 0:
                return
        self.admit(
            gate,
            controller,
            rows,
            free,
            x,
            {"pressure": gate.feedback.copy()},
            available,
        )
        if track:
            e = gate.history[-1]
            update_skips(self.skips, e["candidates"], e["selected"])
