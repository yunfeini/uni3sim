"""A P admission proposal can change the downstream ordering of the same burst."""

from collections import deque

ARMS = ("A", "S", "R", "PA", "PS", "PR")


class Coordinator:
    def __init__(self, cfg, role):
        if role not in ("prefill", "decode") or (
            ("arm" in cfg) == ("router" in cfg)
            or ("arm" in cfg and cfg["arm"] not in ARMS)
        ):
            raise ValueError("invalid PD event policy")
        self.cfg = cfg
        self.signal = None
        self.pending = None
        self.history = deque(maxlen=10)
        self.current = []

    def offer(self, obs, profile, n, window, now):
        if not n:
            return 0
        if self.signal and self.signal[0] == window:
            raise ValueError("duplicate proposal")
        arm = self.cfg.get("arm")
        if arm is None:
            arm = select(obs, profile, n, self.cfg["router"])
        self.signal = self.pending = (window, arm, now, n)
        return n if arm.startswith("P") else 0

    def receive(self, signal):
        window, arm, _now, n = signal
        if arm not in ARMS or n <= 0 or (self.signal and window <= self.signal[0]):
            raise ValueError("invalid PD signal")
        self.signal = signal

    def order(self, window, now):
        if not self.signal or self.signal[0] != window:
            return "A"
        if now < self.signal[2]:
            raise ValueError("future signal")
        return self.signal[1][-1]

    def boundary(self, estimator):
        # Keep complete cohorts. Within the current cohort all completions
        # update immediately. Earlier order must not leak across paired arms.
        self.history.append(sorted(self.current))
        self.current = []
        estimator.completed.clear()
        for cohort in self.history:
            estimator.completed.extend(cohort)


def features(obs, profile, n, coef, context):
    """Return only information available before this first P proposal."""
    import numpy as np

    from . import delay_actor as delay

    p, d = (np.asarray(profile[k]["log_q"]) for k in ("prefill", "decode"))
    v = np.r_[p[[1, 2, 4]], d[[1, 2, 4]], p[4] - p[1], d[4] - d[1]]
    if context == "profile":
        return v
    x, w = np.asarray(obs["prompt"]), np.asarray(obs["wait"])
    if not 0 < n < len(x) or len(x) != len(w) or np.any(w < 0):
        raise ValueError("invalid proposal")
    # Differences between observed waiting ages are ingress gaps, even
    # when the scheduling clock lags the arrivals.
    gap = np.abs(np.diff(w))
    span = x.sum() / 30000
    v = np.r_[
        v,
        n / len(x),
        len(x),
        np.log(span),
        np.log(x.max() / x.min()),
        np.sort(x)[-n:].sum() / x.sum(),
        np.log1p(1000 * w.max()),
        np.log1p(1000 * gap.mean()),
        np.log1p(1000 * gap[-1]),
        np.log1p(span / (gap.mean() + 1e-5)),
        len(obs["backlog"]),
        np.log1p(sum(obs["backlog"])),
        obs["index"],
    ]
    if context == "local":
        return v
    if context != "cross":
        raise ValueError("unknown event context")
    running, queued, reserved, blocked = obs["pressure"]
    a = delay.features(obs, profile, coef)
    v = np.r_[
        v,
        1 - running,
        queued,
        reserved,
        blocked,
        np.subtract(obs["pressure"], obs["previous"]),
        np.log1p(max(obs["ages"], default=0) * 1000),
        np.log1p(1000 * sum(obs["ages"])),
        a[n, [0, 1, 2, 3, 4, 10, 12, 13]],
        a[0, 13],
        (running + queued + reserved + len(x) / 4 - 1) * span,
    ]
    if not np.isfinite(v).all():
        raise ValueError("invalid joint features")
    return v


def encode(x, mu, sd):
    import numpy as np

    return np.r_[1.0, np.clip((x - mu) / sd, -3, 3) / np.sqrt(len(x))]


def choose(out, policy):
    import numpy as np

    if not np.isfinite(out).all() or out.shape != (len(ARMS), 5):
        raise ValueError("invalid action scores")
    # Positive utility relative to passing, with separate tail and TPS heads.
    values = out[:, 0] - policy["risk"] * np.maximum(0.0, out[:, 2:4] - 1).sum(axis=1)
    allowed = [ARMS.index(m) for m in policy["menu"]]
    return ARMS[max(allowed, key=lambda k: values[k])]


def select(obs, profile, n, policy):
    import numpy as np

    if policy["arms"] != list(ARMS):
        raise ValueError("policy schema mismatch")
    x = features(obs, profile, n, policy["coef"], policy["context"])
    z = encode(x, policy["mu"], policy["sd"])
    return choose((z @ np.asarray(policy["weights"])).reshape(len(ARMS), 5), policy)
