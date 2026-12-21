"""One exchange at a decode admission conflict, with optional PD feedback."""

from collections import deque

import numpy as np

from . import strategy_map


def pair(rows, free):
    if not 0 < free < len(rows):
        return None
    # Break ties in favour of the longest waiting admitted request.
    old = max(range(free), key=lambda i: (rows[i][4], i))
    new = min(range(free, len(rows)), key=lambda i: rows[i][4])
    return (old, new) if rows[new][4] < rows[old][4] else None


def describe(rows, free, indices, now, running, estimator, controller):
    a, b = (rows[i] for i in indices)
    obs = {
        "free": free,
        "waiting": len(rows),
        "gap": now - min(r[0] for r in rows),
        "span": rows[-1][0] - rows[0][0],
        "running": sorted(
            max(0, int(r.num_computed_tokens or 0) - controller._input_tokens(r))
            for r in running
        ),
        "confidence": estimator.shorter_probability(b, a),
    }
    for key, r in (("old", a), ("new", b)):
        values, p = estimator.distribution(r[6], r[7])
        idx = np.argsort(values)
        tail = values[idx][np.searchsorted(p[idx].cumsum(), 0.95)]
        obs[key] = [r[6], r[4], r[5], max(0.0, now - r[0]), float(tail)]
    return obs


class DecodeEvent:
    def __init__(self, cfg):
        if (
            type(cfg.get("limit")) is not int
            or not 1 <= cfg["limit"] <= 3
            or ("probe" in cfg) == ("model" in cfg)
            or "probe" in cfg
            and cfg["probe"] not in range(-1, cfg["limit"])
            or "refresh" in cfg
            and (type(cfg["refresh"]) is not int or cfg["refresh"] <= 0)
            or "model" in cfg
            and "profile" not in cfg
            or "handoff" in cfg
            and (
                "model" not in cfg
                or cfg["handoff"] not in ("renew", "clear", "cap", "veto")
            )
        ):
            raise ValueError("invalid decode stopping policy")
        self.style = cfg.get("model", {}).get("kind")
        if self.style in ("hierarchy", "rolling") and cfg.get("handoff") != "renew":
            raise ValueError("window actor requires handoff observations")
        self.profile_history = []
        self.window_profile = None
        self.arm = None
        self.cfg = cfg
        self.feedback = None
        self.history = deque(maxlen=10)
        self.current = []
        self.vetoed = False
        self.epoch = 0
        self.index = 0
        self.used = False

    def boundary(self, estimator):
        if self.style in ("hierarchy", "rolling"):
            self.profile_history = strategy_map.append_window(
                self.profile_history, self.current
            )
            self.window_profile = None
            self.arm = None
        self.history.append(sorted(self.current))
        self.current = []
        estimator.completed.clear()
        for batch in self.history:
            estimator.completed.extend(batch)
        self.vetoed = False
        self.epoch = 0
        self.index = 0
        self.used = False

    def decide(self, gate, controller, rows, free, running):
        extra = {}
        if "refresh" in self.cfg:
            # Optional pressure ablation. Count only feedback already received
            # in this window, including completions while no conflict existed.
            completed = len(self.current)
            epoch = completed // self.cfg["refresh"]
            if epoch != self.epoch:
                self.epoch = epoch
                self.index = 0
                self.used = False
            extra = {"completed": completed}
        if self.used or self.index >= self.cfg["limit"]:
            return
        indices = pair(rows, free)
        if not indices:
            return
        obs = describe(
            rows, free, indices, controller.now, running, gate.estimator, controller
        )
        obs["index"] = self.index
        if "handoff" in self.cfg:
            if self.feedback is None or self.feedback["now"] != controller.now:
                raise ValueError("stale handoff state")
            obs.update(kv=self.feedback, vetoed=self.vetoed)
            if self.style in ("hierarchy", "rolling"):
                if self.window_profile is None:
                    self.window_profile = strategy_map.rolling(
                        self.profile_history, self.cfg["profile"]
                    )
                    self.arm = (
                        strategy_map.route(obs, self.window_profile, self.cfg["model"])
                        if self.style == "hierarchy"
                        else "renew"
                    )
                obs.update(
                    arm=self.arm,
                    window_profile=self.window_profile,
                    history_size=sum(map(len, self.profile_history)),
                )
            extra["proposed"] = select(obs, self.cfg["profile"], self.cfg["model"])
            flip = extra["proposed"] and permit(
                obs, obs.get("arm", self.cfg["handoff"])
            )
        else:
            flip = choose(obs, self.cfg)
        if extra.get("proposed") and not flip:
            self.vetoed = True
        order = [r[1] for r in rows]
        gate.history.append(
            {
                **extra,
                "window": controller.windows_finalized,
                "t": controller.now,
                "candidates": order.copy(),
                "pair": list(indices),
                "obs": obs,
                "action": int(flip),
            }
        )
        self.index += 1
        gate.events += 1
        gate.counts["swap" if flip else "arrival"] += 1
        if flip:
            i, j = indices
            order[i], order[j] = order[j], order[i]
            gate.ranks = {rid: k for k, rid in enumerate(order)}
            gate.reorders += 1
            self.used = True


def choose(obs, cfg):
    if "probe" in cfg:
        return obs["index"] == cfg["probe"]
    proposed = select(obs, cfg["profile"], cfg["model"])
    if not proposed or "handoff" not in cfg:
        return proposed
    return permit(
        obs,
        obs["arm"]
        if cfg["model"]["kind"] in ("rolling", "hierarchy")
        else cfg["handoff"],
    )


def permit(obs, rule):
    kv = obs["kv"]
    if any(kv[k] < 0 for k in ("pending", "oldest", "copying", "prefill", "prompt")):
        raise ValueError("invalid handoff measurements")
    if rule == "UB":
        return False
    if rule in ("renew", "Roll"):
        return True
    if rule == "veto":
        return obs["vetoed"] or not kv["pending"]
    if rule == "clear":
        return not kv["pending"]
    if rule == "cap":
        return kv["pending"] < 4 and kv["oldest"] < 0.02
    raise ValueError("unknown handoff rule")


def features(obs, profile, context):
    a, x, u, t, s = obs["old"]
    b, y, v, h, r = obs["new"]
    probability = obs["confidence"]
    gap = np.log(x / y)
    z = [probability - 0.5, gap, np.log(s / r), np.log(a / b), min(u, v)]
    if context in ("handoff", "distribution"):
        v = obs["kv"]
        pressure = np.log1p(v["pending"])
        age = np.log1p(1000 * v["oldest"])
        z.extend(
            [
                pressure,
                age,
                v["copying"],
                np.log1p(v["prefill"]),
                np.log1p(v["prompt"] / 30),
                obs["free"],
                obs["waiting"],
                np.log1p(1000 * t),
                np.log1p(sum(obs["running"])),
                pressure * gap,
                age * (probability - 0.5),
                pressure * np.log(s / r),
            ]
        )
    if context in ("local", "profile"):
        age = obs["running"]
        z.extend(
            [
                obs["index"],
                obs["free"],
                obs["waiting"],
                np.log1p(t * 1000),
                np.log1p(h * 1000),
                np.log1p(obs["gap"] * 1000),
                np.log1p(max(age, default=0)),
                np.log1p(sum(age)),
                np.log1p(x),
                np.log1p(y),
                np.log1p(s),
                np.log1p(r),
                gap * (probability - 0.5),
                np.log1p(max(0.0, obs["span"]) * 1000),
            ]
        )
    if context in ("profile", "distribution"):
        for role in ("prefill", "decode"):
            q = profile[role]["log_q"]
            z.extend([q[1], q[2], q[4], q[4] - q[1], gap * (q[4] - q[1])])
    if (
        context not in ("pair", "local", "profile", "handoff", "distribution")
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid D feature vector")
    return np.asarray(z)


def encode(x, mean, sd):
    return np.r_[1.0, np.clip((x - mean) / sd, -3.0, 3.0) / np.sqrt(len(x))]


def select(obs, profile, model):
    if model["kind"] in ("hierarchy", "rolling"):
        key = "rolling_lower" if obs["arm"] == "Roll" else "lower"
        return select(obs, obs["window_profile"], model[key])
    if model["kind"] == "constrained":
        if (
            obs["confidence"] < model["min_probability"]
            or obs["waiting"] - obs["free"] < model["surplus"]
        ):
            return False
        # Avoid pushing the incumbent's estimated completion beyond the
        # historical tail. Use two thresholds from the frozen Gauss8 profile.
        risk = model["risk"]
        if not risk:
            return True
        old, new = obs["old"], obs["new"]
        limit = profile["decode"]["log_q"][4 if risk == 1 else 3]
        return bool(np.log(old[1] + new[1] + old[3] / 0.0046) <= limit)
    if model["kind"] == "guard":
        return bool(obs["confidence"] >= model["min_probability"])
    x = features(obs, profile, model["context"])
    z = encode(x, model["mu"], model["sd"])
    score = z @ np.asarray(model["weights"])
    if "risk_heads" in model:
        risks = z @ np.asarray(model["risk_heads"])
        score -= model["penalty"] * np.maximum(0.0, risks).sum()
    return bool(score > model["margin"])
