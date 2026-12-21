"""Non-preemptive, event-driven choice of ordering keys for v10."""
from __future__ import annotations

import numpy as np

ACTIONS = ("fcfs", "sjf", "uniboost", "v19")
STATIC_DIM = 3
DYNAMIC_DIM = 4


class ExpertGate:
    """Small categorical actor. Sample only while gathering PPO trajectories."""

    def __init__(self, config):
        self.context = list(config["context"])
        if len(self.context) != STATIC_DIM or not np.isfinite(self.context).all():
            raise ValueError("invalid deployment context")
        self.training = bool(config.get("sample", False))
        self.guard_sjf = bool(config.get("guard_sjf", False))
        if self.guard_sjf and self.training:
            raise ValueError("SJF guard is an evaluation ablation only")
        self.guarded = 0
        self.stride = int(config.get("stride", 4))
        if self.stride < 1:
            raise ValueError("stride must be positive")
        self.seed = int(config.get("seed", 0))
        self.rng = None
        self.events = 0
        self.action = "fcfs"
        self.history = []
        self.counts = dict.fromkeys(ACTIONS, 0)
        with np.load(config["weights"], allow_pickle=False) as data:
            if tuple(data["actions"]) != ACTIONS:
                raise ValueError("incompatible gate actions")
            self.layers = [(data[f"{i}.weight"], data[f"{i}.bias"]) for i in (0, 2, 4)]
        self.logits(self.context + [0.] * DYNAMIC_DIM)

    def logits(self, x):
        x = np.asarray(x, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        if x.shape != (len(ACTIONS),) or not np.isfinite(x).all():
            raise ValueError("invalid gate logits")
        return x

    def decide(self, controller, waiting, running):
        if len(waiting) < 2 or len(running) >= controller.k:
            return
        self.events += 1
        if (self.events - 1) % self.stride:
            return
        candidates = list(waiting)
        sizes = [controller._input_tokens(req) for req in candidates]
        predictions = [controller._pred_total(req) for req in candidates]
        decode = all(controller._is_decode_phase(req) for req in candidates)
        # Independent random streams in the prefill and decode processes.
        if self.rng is None:
            self.rng = np.random.default_rng([self.seed, int(decode)])
        x = self.context + [
            float(decode), len(candidates) / controller.k,
            1 - min(sizes) / max(max(sizes), 1),
            1 - min(predictions) / max(max(predictions), 1e-9)]
        logits = self.logits(x).astype(float)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        index = int(self.rng.choice(len(p), p=p) if self.training else np.argmax(p))
        self.action = ACTIONS[index]
        if (self.guard_sjf and self.action == "sjf"
                and not controller.predictor.beats_global()):
            self.action = "fcfs"
            self.guarded += 1
        self.counts[self.action] += 1
        if self.training:
            self.history.append(dict(x=x, action=index, logp=float(np.log(p[index]))))

    def stats(self):
        return dict(events=self.events, counts=self.counts, trajectory=self.history,
                    guarded=self.guarded)
