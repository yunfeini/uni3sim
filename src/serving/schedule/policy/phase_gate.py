"""Select an ordering only when a different waiting request could be served."""
from __future__ import annotations

from collections import deque
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .batch_actor import BATCH_FEATURES, BatchPolicy, batch_features, candidate_items
    from .residual_actor import ResidualPolicy
else:
    from batch_actor import BATCH_FEATURES, BatchPolicy, batch_features, candidate_items
    from residual_actor import ResidualPolicy

ROLES = ("prefill", "decode", "colocated")
FEATURES = (*ROLES, "occupancy", "free_fraction", "cost_gap", "prompt_gap",
            "response_gap", "support", "age_gap", "oldest_age", "response_share",
            "log_prompt", "log_response")
ACTIONS = ("arrival", "shortest")
CROSS_FEATURES = (*FEATURES, "d_shortest", "d_running", "d_waiting", "d_reserved", "handoff_blocked")
ACTOR_FEATURES = (*FEATURES, *CROSS_FEATURES[len(FEATURES)+1:], *BATCH_FEATURES)


def checked_bytes(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"phase policy artifact changed: {path}")
    return data


class ResidualEstimator:
    """Empirical E[Y-a | Y>a, input bucket], shrunk toward the pooled survivor mean."""

    def __init__(self, prior):
        table = np.asarray(prior, dtype=float)
        if (table.ndim != 2 or table.shape[1] != 2 or len(table) < 8
                or not np.isfinite(table).all() or np.min(table) <= 0):
            raise ValueError("invalid historical input/output pairs")
        self.edges = np.unique(np.quantile(table[:, 0], np.arange(1, 8) / 8))
        self.history = deque(maxlen=512)
        self.cache = {}
        for x, y in table:
            self._append_history(x, y)

    def observe(self, prompt, output):
        self._append_history(prompt, output)

    def _append_history(self, prompt, output):
        self.history.append((int(np.searchsorted(self.edges, prompt, side="right")), output))
        self.cache.clear()

    def predict(self, prompt, attained):
        bucket = int(np.searchsorted(self.edges, prompt, side="right"))
        key = bucket, attained
        if key not in self.cache:
            survivors = [(b, y - attained) for b, y in self.history if y > attained]
            pooled = sum(v for _, v in survivors) / len(survivors) if survivors else 1.
            local = [v for b, v in survivors if b == bucket]
            n = len(local)
            self.cache[key] = ((sum(local) + 8 * pooled) / (n + 8), n / (n + 8))
        return self.cache[key]

    def distribution(self, prompt, attained):
        """Discrete survivor distribution with the same shrinkage as predict()."""
        bucket = int(np.searchsorted(self.edges, prompt, side="right"))
        survivors = [(b, y - attained) for b, y in self.history if y > attained]
        if not survivors:
            return np.array([1.]), np.array([1.])
        values = np.array([v for _, v in survivors])
        mass = np.array([float(b == bucket) for b, _ in survivors]) + 8 / len(values)
        return values, mass / mass.sum()

    def shorter_probability(self, new, old):
        """Compare independent draws in equivalent decode tokens, half credit for ties."""
        def service(row):
            x, p = self.distribution(row[6], row[7])
            return x + row[3] / 40., p
        x, px = service(new)
        y, py = service(old)
        delta = y[None, :] - x[:, None]
        return float(np.sum((1. + np.sign(delta)) * px[:, None] * py[None, :]) / 2)


def crps(values, weights, y):
    """E|X-y| - E|X-X'|/2 via the weighted empirical CDF."""
    order = np.argsort(values)
    x, p = values[order], weights[order]
    return float(p @ np.abs(x-y) - (p*x) @ (2*p.cumsum() - p - 1))


class LocalResidual(ResidualEstimator):
    """Mix a fixed survivor prior with completed requests close in log prompt size."""

    def __init__(self, prior, bandwidth, strength):
        super().__init__(prior)
        if not all(math.isfinite(v) and v > 0 for v in (bandwidth, strength)):
            raise ValueError("invalid residual kernel")
        self.bandwidth, self.strength = bandwidth, strength
        self.completed = deque(maxlen=128)

    def observe(self, prompt, output):
        self.completed.append((prompt, output))

    def _mixture(self, prompt, attained):
        local = [(y - attained, math.exp(-abs(math.log(x / prompt)) / self.bandwidth))
                 for x, y in self.completed if y > attained]
        mass = sum(w for _, w in local)
        return local, mass, mass / (mass + self.strength)

    def predict(self, prompt, attained):
        baseline, support = super().predict(prompt, attained)
        local, mass, weight = self._mixture(prompt, attained)
        mean = (self.strength * baseline + sum(v*w for v, w in local)) / (self.strength + mass)
        return mean, weight + (1-weight) * support

    def distribution(self, prompt, attained):
        values, probs = super().distribution(prompt, attained)
        local, mass, _ = self._mixture(prompt, attained)
        x = np.concatenate((values, [v for v, _ in local]))
        p = np.concatenate((probs * self.strength, [w for _, w in local]))
        return x, p / (self.strength + mass)


class RankedResidual(ResidualEstimator):
    """A convex combination of causal survivor distributions per deployment."""

    def __init__(self, prior, local, weights):
        self.models = (LocalResidual(prior, **local),
                       LocalResidual(prior, bandwidth=.1, strength=.25),
                       LocalResidual(prior, bandwidth=2., strength=.25),
                       ResidualEstimator(prior))
        self.weights = np.asarray(weights, dtype=float)
        if (self.weights.shape != (len(self.models),) or not np.isfinite(self.weights).all()
                or self.weights.min() < 0 or abs(self.weights.sum()-1.) > 1e-7):
            raise ValueError("invalid residual mixture")

    def observe(self, prompt, output):
        for model in self.models[:-1]:
            model.observe(prompt, output)

    def components(self, prompt, attained):
        return np.asarray([m.predict(prompt, attained) for m in self.models])

    def predict(self, prompt, attained):
        return tuple(map(float, self.weights @ self.components(prompt, attained)))

    def distribution(self, prompt, attained):
        parts = [m.distribution(prompt, attained) for m in self.models]
        return (np.concatenate([x for x, _ in parts]),
                np.concatenate([w*p for w, (_, p) in zip(self.weights, parts)]))


class AdaptiveResidual(ResidualEstimator):
    """Weight two conditional distributions by completed-request forecast scores."""

    def __init__(self, early, recent, attained):
        self.models = (ResidualEstimator(early), ResidualEstimator(recent))
        self.attained = attained
        self.log_odds = 0.

    @property
    def recent_weight(self):
        return 1 / (1 + math.exp(-self.log_odds))

    def observe(self, prompt, output):
        # Score before observing this label. D never receives a one-token response.
        a = self.attained
        if output > a:
            old, recent = [crps(*model.distribution(prompt, a), output-a) for model in self.models]
            gain = (old-recent) / max(old+recent, 1.)
            self.log_odds = max(-3., min(3., .9*self.log_odds + gain))
        for model in self.models:
            model.observe(prompt, output)

    def predict(self, prompt, attained):
        w = self.recent_weight
        early, recent = [model.predict(prompt, attained) for model in self.models]
        return tuple((1-w)*x + w*y for x, y in zip(early, recent))

    def distribution(self, prompt, attained):
        w = self.recent_weight
        (x, p), (y, q) = [model.distribution(prompt, attained) for model in self.models]
        return np.concatenate((x, y)), np.concatenate((p*(1-w), q*w))


class PhaseGate:
    """Use virtual time for the window ablation, actual conflicts for event mode."""

    def __init__(self, cfg, role):
        self.role = role
        self.mode = cfg["mode"]
        self.cross = cfg.get("cross_pool") if role == "prefill" else None
        self.prefill_actor = None
        self.decode_event = None
        if "decode_event" in cfg:
            from .decode_event import DecodeEvent
            if (role == "colocated" or not cfg.get("prefill_uniboost")
                    or not cfg.get("cross_pool", {}).get("d_shortest")
                    or "local_residual" not in cfg or cfg.get("mode") != "arrival"
                    or any(k in cfg for k in ("rank_probe", "batch_actor", "joint_event", "rank_weights"))):
                raise ValueError("decode events require the dynamic UniBoost base")
            if cfg["decode_event"].get("model", {}).get("kind") == "dual_rank":
                from .neural_rank import NeuralRank, PrefillRank, role_config
                local = role_config(cfg["decode_event"], role)
                if role == "prefill":
                    self.prefill_actor = PrefillRank(local)
                else:
                    self.decode_event = NeuralRank(local)
            elif role == "decode":
                event = cfg["decode_event"]
                if event.get("model", {}).get("kind") == "neural_rank":
                    from .neural_rank import NeuralRank
                    self.decode_event = NeuralRank(event)
                else:
                    self.decode_event = DecodeEvent(event)
        self.joint = None
        if "joint_event" in cfg:
            from .joint_event import Coordinator
            if (not cfg.get("release_feedback") or not cfg.get("cross_pool", {}).get("d_shortest")
                    or "local_residual" not in cfg or cfg.get("mode") != "phase"
                    or cfg.get("clock", "event") != "event" or cfg.get("decode_min_probability")
                    or cfg.get("subset_actor", {}).get("wait", {}).get("model", {}).get("kind") != "delay_v16"):
                raise ValueError("joint event requires V16 feedback and local residuals")
            self.joint = Coordinator(cfg["joint_event"], role)
        self.feedback = None
        self.admission = cfg.get("subset_actor") if role == "prefill" else None
        self.subset_events = []
        if self.admission is not None:
            # A feedback-aware stopping policy may also run against D shortest.
            # Open-loop masks and single-branch probes remain SA-only.
            joint = (cfg.get("release_feedback") is True
                     and self.admission.get("wait", {}).get("model", {}).get("kind")
                     in ("delay_v16", "risk_v17"))
            if (self.cross is None or self.mode != "phase" or (self.cross["d_shortest"] and not joint)
                    or cfg.get("hold_prefill_once") or cfg.get("hold_prefill_subset_once")):
                raise ValueError("subset actor requires SA or feedback-aware joint admission")
        self.frozen = cfg.get("freeze_estimator", False)
        self.forecasts = {} if cfg.get("audit_forecasts") else None
        self.rank_probe = cfg.get("rank_probe") if role != "prefill" else None
        self.batch = cfg.get("batch_actor")
        if self.rank_probe is not None and (
                type(self.rank_probe) is not int or self.rank_probe < -1
                or "local_residual" not in cfg or "rank_weights" in cfg):
            raise ValueError("invalid single-slot probe")
        if "rank_weights" in cfg and "local_residual" not in cfg:
            raise ValueError("ranked residual requires a local kernel")
        if role == "colocated" and "colocated_event" in cfg:
            # The same actor can serve both deployments. No downstream pool here.
            self.cross = dict(cfg["colocated_event"], d_shortest=False)
            self.feedback = [0.] * 4
        if "cross_pool" in cfg and role == "decode":
            self.mode = "phase" if cfg["cross_pool"]["d_shortest"] else "arrival"
        if self.cross is not None:
            if not isinstance(self.cross.get("d_shortest"), bool) or self.mode == "prompt":
                raise ValueError("invalid downstream policy")
            if cfg.get("clock", "event") != "event" or cfg.get("min_probability"):
                raise ValueError("cross-pool intervention requires raw event actions")
        self.clock = cfg.get("clock", "event")
        if (role not in ROLES or self.clock not in ("event", "window") or
                self.mode not in ("arrival", "prompt", "phase", "response", "learned")):
            raise ValueError("unknown phase configuration")
        self.estimator = None
        if role != "prefill":
            prior = json.loads(checked_bytes(cfg["prior"], cfg["prior_sha256"]))
            if "local_residual" in cfg:
                if self.frozen or "recent" in cfg:
                    raise ValueError("local residual requires completion feedback")
                if self.rank_probe is not None:
                    if self.cross is not None or self.mode != "phase" or self.clock != "event":
                        raise ValueError("ranking probes require fixed phase scheduling")
                    self.estimator = RankedResidual(prior, cfg["local_residual"], [1., 0., 0., 0.])
                elif "rank_weights" in cfg:
                    self.estimator = RankedResidual(prior, cfg["local_residual"], cfg["rank_weights"])
                else:
                    self.estimator = LocalResidual(prior, **cfg["local_residual"])
            elif "recent" in cfg:
                recent = json.loads(checked_bytes(cfg["recent"], cfg["recent_sha256"]))
                self.estimator = AdaptiveResidual(prior, recent, int(role == "decode"))
            else:
                self.estimator = ResidualEstimator(prior)
        self.layers = []
        self.rng = None
        self.batch_policy = None
        self.residual = None
        if self.batch is not None:
            if (self.rank_probe is not None or self.clock != "event" or "local_residual" not in cfg
                    or "sample_seed" in cfg or cfg.get("min_probability")
                    or (role != "decode" and self.cross is None)
                    or (self.cross is not None and "flip" in self.cross)):
                raise ValueError("invalid batch actor configuration")
            if "residual" in self.batch:
                if (not self.batch.get("items") or any(k in self.batch for k in ROLES)
                        or (role != "decode" and self.mode != "learned")
                        or (role == "decode" and self.mode != "phase")):
                    raise ValueError("residual actor needs deterministic phase reference")
                item = self.batch["residual"][role]
                self.residual = ResidualPolicy(checked_bytes(item["path"], item["sha256"]),
                                               ACTOR_FEATURES, role, self.batch.get("seed"),
                                               item.get("guard"))
            elif role in self.batch:
                item = self.batch[role]
                self.batch_policy = BatchPolicy(checked_bytes(item["path"], item["sha256"]),
                                                ACTOR_FEATURES, role, self.batch.get("seed"))
        if self.mode == "learned":
            raw = checked_bytes(cfg["weights"], cfg["sha256"])
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                schema = CROSS_FEATURES if self.cross is not None else FEATURES
                if tuple(data["features"]) != schema or tuple(data["actions"]) != ACTIONS:
                    raise ValueError("incompatible phase actor")
                self.layers = [(data[f"{i}.weight"], data[f"{i}.bias"]) for i in (0, 2, 4)]
            if "sample_seed" in cfg:
                self.rng = np.random.default_rng([int(cfg["sample_seed"]), ROLES.index(role)])
        self.current = 0
        self.min_probability = float(cfg.get("min_probability", 0.))
        if "decode_min_probability" in cfg:
            if ("cross_pool" not in cfg or not cfg["cross_pool"]["d_shortest"]
                    or self.min_probability or role == "colocated"):
                raise ValueError("decode confidence requires shortest-first PD decode")
            if role == "decode":
                self.min_probability = float(cfg["decode_min_probability"])
        if not 0. <= self.min_probability <= 1. or (self.min_probability and self.rng is not None):
            raise ValueError("probability guard is for deterministic evaluation only")
        self.guarded = 0
        self.last_window = None
        self.ranks = {}
        self.events = self.reorders = self.opportunities = self.updates = 0
        self.history = []
        self.counts = dict.fromkeys(ACTIONS if self.rank_probe is None and self.decode_event is None and self.prefill_actor is None else ("arrival", "swap"), 0)

    def set_feedback(self, pressure, blocked):
        if (self.cross is None or len(pressure) != 3 or type(blocked) is not bool
                or any(not math.isfinite(v) or v < 0 for v in pressure)):
            raise ValueError("invalid decode feedback")
        self.feedback = [*pressure, float(blocked)]

    def defer_subset(self, controller, scheduler):
        if self.admission and "wait" in self.admission:
            from .wait_actor import dispatch
            return dispatch(self, controller, scheduler)
        # One opportunity per 10 s burst, independent of a rank disagreement.
        window = controller.windows_finalized
        if (self.admission is None or scheduler.running or not 3 <= len(scheduler.waiting) <= 4
                or self.subset_events and self.subset_events[-1]["window"] == window):
            return ()
        if self.feedback is None or controller.k != 4:
            raise ValueError("missing D feedback or unsupported P capacity")
        rows = sorted((r.arrival_time, r.request_id, controller._input_tokens(r))
                      for r in scheduler.waiting)
        obs = dict(prompt=[r[2] for r in rows],
                   wait=[round(max(0., controller.now-r[0]), 8) for r in rows],
                   pressure=list(self.feedback))
        chosen = ()
        if self.admission:
            from .subset_actor import select
            chosen = select(obs, **self.admission)
        ids = [r[1] for r in rows]
        held = [ids[i] for i in chosen]
        self.subset_events.append(dict(window=window, t=controller.now, obs=obs,
                                       candidates=ids, held=held))
        return held

    def record_dispatch(self, output):
        if ((self.decode_event is not None or self.cross is not None or self.rank_probe is not None or self.batch is not None)
                and self.history and "dispatch" not in self.history[-1]):
            self.history[-1]["dispatch"] = list(output.num_scheduled_tokens)
            if "available" in self.history[-1]:
                self.history[-1]["scheduled"] = dict(output.num_scheduled_tokens)

    def _probe_pair(self, controller, rows, free):
        # Hold the rest of the queue fixed. This experiment compares two feasible
        # admissions at one vacancy, including cases where current scores tie.
        if free != 1:
            return
        flip = self.rank_probe == len(self.history)
        self.events += 1
        self.counts["swap" if flip else "arrival"] += 1
        self.history.append(dict(
            t=controller.now, candidates=[r[1] for r in rows], free=free,
            action=int(flip), updates=self.updates,
            pair=[dict(prompt=r[6], attained=r[7], pre=r[3],
                       means=self.estimator.components(r[6], r[7])[:, 0].tolist())
                  for r in rows[:2]]))
        if flip:
            rows[0], rows[1] = rows[1], rows[0]
            self.reorders += 1
        self.ranks = {r[1]: j for j, r in enumerate(rows)}

    def observe(self, prompt, output):
        if self.estimator is not None and prompt and not self.frozen:
            if self.joint is not None:
                self.joint.current.append((prompt, output))
            if self.decode_event is not None:
                self.decode_event.current.append((prompt, output))
            self.estimator.observe(prompt, output)
            self.updates += 1

    def policy(self, x):
        if not self.layers:
            enabled = (self.mode == "phase"
                       or self.mode == "prompt" and self.role != "decode"
                       or self.mode == "response" and self.role == "decode")
            return int(enabled), 0.
        v = np.asarray(x, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            v = w @ v + b
            if i < 2:
                v = np.tanh(v)
        probs = np.exp(v.astype(float) - float(v.max()))
        probs /= probs.sum()
        a = int(self.rng.choice(2, p=probs) if self.rng is not None else np.argmax(probs))
        return a, math.log(probs[a])

    def decide(self, controller, waiting, running):
        if self.prefill_actor is not None and self.history and "dispatch" not in self.history[-1]:
            # Honor the ordered prefix chosen immediately before materialization.
            return
        self.ranks = {}
        free = int(controller.k) - len(running)
        if free <= 0 or len(waiting) < 2:
            return
        self.opportunities += 1
        rows = []
        for req in waiting:
            prompt = controller._input_tokens(req)
            progress = int(req.num_computed_tokens or 0)
            # A decode destination receives a prompt KV plus the first emitted token.
            attained = max(progress - prompt, 0) + int(self.role == "decode" or progress >= prompt)
            response, support = (self.estimator.predict(prompt, attained)
                                 if self.estimator is not None else (0., 1.))
            pre = 0 if self.role == "decode" else max(prompt - progress, 0)
            cost = pre / 30000. + response / 750.
            rows.append((float(req.arrival_time), str(req.request_id), cost,
                         pre, response, support, prompt, attained))
        if self.decode_event is not None:
            # DynamicRequestQueue already iterates in native UniBoost order.
            self.decode_event.decide(self, controller, rows, free, running)
            return
        if self.prefill_actor is not None:
            self.prefill_actor.decide(self, controller, rows, free, running)
            return
        rows.sort()
        if self.rank_probe is not None:
            self._probe_pair(controller, rows, free)
            return
        # The prompt-only ablation makes no use of output estimates for ordering.
        order = sorted(rows, key=lambda r: r[3] if self.mode == "prompt" else r[2])
        if rows == order:
            return
        i = next(i for i, (a, b) in enumerate(zip(rows, order)) if a != b)
        if i >= free:
            return
        self.events += 1
        if self.forecasts is not None and self.estimator is not None:
            # Store first-conflict forecasts only. Targets are joined offline.
            for row in rows:
                rid, prompt, attained = row[1], row[6], row[7]
                if rid not in self.forecasts:
                    self.forecasts[rid] = dict(prompt=prompt, attained=attained,
                                               prediction=row[4], updates=self.updates)
        old, new = rows[i], order[i]
        scale = max(old[2], new[2], 1e-6)
        x = [float(self.role == r) for r in ROLES] + [
            len(rows) / controller.k, free / controller.k,
            (old[2]-new[2])/scale, (old[3]-new[3])/30000./scale,
            (old[4]-new[4])/750./scale, min(old[5], new[5]),
            math.tanh((new[0]-old[0])/scale),
            math.tanh(max(0., controller.now-old[0])/scale),
            old[4]/750./scale, math.log1p(old[6])/9., math.log1p(old[4])/8.]
        extra = {}
        if isinstance(self.estimator, AdaptiveResidual):
            extra["recent_weight"] = self.estimator.recent_weight
        if self.cross is not None or self.batch is not None:
            if self.cross is not None and self.feedback is None:
                raise ValueError("missing downstream state")
            pressure = self.feedback if self.cross is not None else [0.] * 4
            extra = dict(pressure=pressure, candidates=[r[1] for r in rows],
                         order=[r[1] for r in order])
            if self.batch is not None:
                extra["features"] = [*x, *pressure, *batch_features(
                    rows, order, free, controller.now, self.estimator, pressure, self.updates)]
                if self.batch.get("items"):
                    extra["items"] = candidate_items(rows, order, free, controller.now, self.estimator)
            if self.cross is not None:
                x += [float(self.cross["d_shortest"]), *pressure]
        threshold = self.min_probability
        if self.clock == "event" or self.last_window != controller.windows_finalized:
            if self.residual is not None:
                extra["base_action"], _ = self.policy(x)
                self.current, logp, extra["prediction"] = self.residual.decide(
                    extra["features"], extra["items"], extra["base_action"], audit=extra)
            elif self.batch_policy is not None:
                self.current, logp = self.batch_policy(extra["features"])
            else:
                self.current, logp = self.policy(x)
            if ((self.cross is not None and self.cross.get("flip") == len(self.history))
                    or (self.batch is not None and self.batch.get("flip") == [self.role, len(self.history)])):
                self.current = 1 - self.current
                logp = None  # Counterfactual branches are never PPO behavior samples.
            if self.joint is not None and self.role == "decode":
                mode = self.joint.order(controller.windows_finalized, controller.now)
                extra.update(order_mode=mode, candidates=[r[1] for r in rows],
                             sorted_ids=[r[1] for r in order])
                self.current = int(mode != "A")
                threshold = .60 if mode == "R" else 0.
            self.last_window = controller.windows_finalized
            self.counts[ACTIONS[self.current]] += 1
            self.history.append(dict(x=x, action=self.current, logp=logp, t=controller.now,
                                     first_difference=i, free=free, **extra))
        if self.current:
            if threshold and self.estimator is not None:
                confidence = self.estimator.shorter_probability(new, old)
                if self.role == "decode" and self.clock == "event":
                    self.history[-1]["confidence"] = confidence
                if confidence < threshold:
                    self.guarded += 1
                    return
            self.ranks = {r[1]: j for j, r in enumerate(order)}
            self.reorders += 1

    def stats(self):
        audit = {} if self.forecasts is None else {"forecasts": self.forecasts}
        if self.admission is not None:
            audit["subset_events"] = self.subset_events
        mode = "batch_actor" if self.batch_policy is not None else self.mode
        if self.residual is not None:
            mode = "residual_actor"
        return dict(role=self.role, mode=mode, clock=self.clock,
                    opportunities=self.opportunities, events=self.events,
                    reorders=self.reorders, counts=self.counts, trajectory=self.history,
                    updates=self.updates, guarded=self.guarded, **audit)
