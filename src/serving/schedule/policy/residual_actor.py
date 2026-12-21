"""A conservative action override on top of a deterministic reference policy."""

import io
import math

import numpy as np

if __package__:
    from .batch_actor import BATCH_FEATURES, ITEM_FEATURES
else:
    from batch_actor import BATCH_FEATURES, ITEM_FEATURES

MARGIN = math.log(0.6 / 0.4)
HEADS = ("switch", "mean", "tail", "throughput")
RISK_FEATURES = (
    "base",
    "queue",
    "slots",
    "delta_ms",
    "delta_share",
    "delta_age",
    "uncertainty",
    "log_response",
    "log_prompt",
    "completion_fraction",
)


def changes_admission(items):
    return any(row[-2] != row[-1] for row in items)


def risk_features(features, items, base):
    """Observable cost of replacing the reference admission set."""
    rows = np.asarray(items, dtype=float)
    sign = (rows[:, -2] - rows[:, -1]) * (2 * base - 1)
    members = np.abs(sign)
    n = max(1.0, members.sum())
    cost = np.expm1(rows[:, 1] * 9) / 30 + np.expm1(rows[:, 2] * 8) / 0.75
    ms = sign @ cost
    return np.array(
        [
            base,
            math.log1p(len(rows)),
            rows[:, -2].sum(),
            np.arcsinh(ms),
            sign @ rows[:, 4],
            sign @ rows[:, 6],
            members @ rows[:, 5] / n,
            members @ rows[:, 2] / n,
            members @ rows[:, 0] / n,
            features[BATCH_FEATURES.index("completion_fraction") - len(BATCH_FEATURES)],
        ]
    )


JOINT_FEATURES = (*RISK_FEATURES, "prefix", "prompt_prefix", "pressure", "blocked")
OUTCOMES = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(float)
RISK_COSTS = np.column_stack((OUTCOMES, OUTCOMES.sum(axis=1) >= 2))


def joint_features(features, items, base):
    batch = dict(zip(BATCH_FEATURES, features[-len(BATCH_FEATURES) :], strict=True))
    return np.r_[
        risk_features(features, items, base),
        batch["prefix_saving"],
        batch["prompt_prefix"],
        batch["pressure_x_prefix"],
        batch["blocked_x_prefix"],
    ]


class JointGuard:
    """Joint harm probabilities with separate policy multipliers per role."""

    def __init__(self, spec, role):
        if (
            spec["role"] != role
            or role not in ("prefill", "decode", "colocated")
            or tuple(spec["features"]) != JOINT_FEATURES
        ):
            raise ValueError("incompatible joint model")
        self.role = role
        self.coef = np.asarray(spec["coef"], dtype=float)
        self.dual = np.asarray(spec["dual"], dtype=float)
        if (
            self.coef.shape != (8, len(JOINT_FEATURES) + 1)
            or self.dual.shape != (4,)
            or not np.isfinite(self.coef).all()
            or not np.isfinite(self.dual).all()
            or (self.dual < 0).any()
        ):
            raise ValueError("invalid joint parameters")

    def evaluate(self, y, features, items, base):
        changed = changes_admission(items)
        x = joint_features(features, items, base)
        scores = self.coef[:, 0] + self.coef[:, 1:] @ x
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        risk = probs @ RISK_COSTS
        adjusted = float(y[0] - MARGIN - risk @ self.dual)
        info = {
            "joint_probabilities": probs.tolist(),
            "risk_costs": risk.tolist(),
            "adjusted_logit": adjusted,
            "admission_change": changed,
        }
        return bool(
            (changed or self.role == "prefill") and adjusted > 0 and sum(y[1:]) > 0
        ), info


class AdmissionGuard:
    """Greedy inference only. The risk head estimates P(mean E2E increase > 1 ms)."""

    def __init__(self, spec, role):
        if role not in ("decode", "colocated") or spec.get("role") != role:
            raise ValueError("invalid admission role")
        self.mode = spec["mode"]
        if self.mode == "admission":
            return
        if self.mode != "risk" or tuple(spec["features"]) != RISK_FEATURES:
            raise ValueError("invalid risk model")
        self.coef = np.asarray(spec["coef"], dtype=float)
        self.limit = spec["limit"]
        if (
            self.coef.shape != (len(RISK_FEATURES) + 1,)
            or not np.isfinite(self.coef).all()
            or not 0 < self.limit < 1
        ):
            raise ValueError("invalid risk parameters")

    def evaluate(self, y, features, items, base):
        changed = changes_admission(items)
        info = {"admission_change": changed, "harm_probability": None}
        if not changed:
            return False, info
        if self.mode == "admission":
            return accept(y, True), info
        x = risk_features(features, items, base)
        z = self.coef[0] + x @ self.coef[1:]
        p = float(np.exp(-np.logaddexp(0.0, -z)))
        info["harm_probability"] = p
        return bool(y[0] > MARGIN and sum(y[1:]) > 0 and p < self.limit), info


def accept(logits, multi):
    # A positive mean component predicts a reduction in average latency.
    return bool(
        logits[0] > MARGIN and (not multi or (logits[1] >= 0 and sum(logits[1:]) > 0))
    )


class ResidualPolicy:
    def __init__(self, raw, features, role, seed=None, guard=None):
        self.rng = (
            None
            if seed is None
            else np.random.default_rng(
                [seed, ("prefill", "decode", "colocated").index(role)]
            )
        )
        n = len(features) + 1
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if (
                data["role"].item() != role
                or tuple(data["features"]) != features
                or tuple(data["items"]) != ITEM_FEATURES
                or tuple(data["heads"]) != HEADS
            ):
                raise ValueError("incompatible residual actor")
            variant = data["variant"].item()
            if variant not in ("residual", "multi", "sets", "updated"):
                raise ValueError("unknown actor")
            self.multi = variant != "residual"
            self.sets = variant in ("sets", "updated")
            dims = {
                "center": (n,),
                "scale": (n,),
                "mask": (n,),
                "phi.weight": (8, len(ITEM_FEATURES)),
                "phi.bias": (8,),
                "hidden.weight": (8, n + 8),
                "hidden.bias": (8,),
                "out.weight": (4, 8),
                "out.bias": (4,),
            }
            self.p = {k: data[k] for k in dims}
        self.guard = None
        if guard is not None:
            kind = JointGuard if guard["mode"] == "joint" else AdmissionGuard
            self.guard = kind(guard, role)
        if self.guard and (seed is not None or not self.multi):
            raise ValueError("guard requires a greedy multi-objective policy")
        if (
            any(
                v.shape != dims[k] or not np.isfinite(v).all()
                for k, v in self.p.items()
            )
            or (self.p["scale"] <= 0).any()
        ):
            raise ValueError("invalid residual parameters")

    def predict(self, features, items, base):
        p = self.p
        x = np.array([*features, float(base)])
        x = np.clip((x - p["center"]) / p["scale"], -3.0, 3.0) * p["mask"]
        pool = np.zeros(8)
        if self.sets:
            pool = np.tanh(np.asarray(items) @ p["phi.weight"].T + p["phi.bias"]).mean(
                0
            )
        h = np.tanh(p["hidden.weight"] @ np.concatenate([x, pool]) + p["hidden.bias"])
        return p["out.weight"] @ h + p["out.bias"]

    def decide(self, features, items, base, audit=None):
        y = self.predict(features, items, base)
        if self.guard:
            switch, info = self.guard.evaluate(y, features, items, base)
            if audit is not None:
                audit.update(info)
            logp = None
        elif self.rng is None:
            switch = accept(y, self.multi)
            logp = None
        else:
            # Explore both branches during the paired on-policy update.
            z = float(y[0]) - MARGIN
            switch = self.rng.random() < np.exp(-np.logaddexp(0.0, -z))
            logp = -float(np.logaddexp(0.0, -z if switch else z))
        return base ^ int(switch), logp, y.tolist()
