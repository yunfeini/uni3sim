"""Window-paced policy controller shared by the policy scheduler and queue.

Owns the virtual clock, the per-window arrival/completion observations fed
to the actor, the retained response-token ``attained`` map (vLLM resets
``num_computed_tokens`` on preemption, DBS keeps its charge), and proactive
preemption against the waiting queue.
"""

from __future__ import annotations

import math
import time
from typing import Mapping

import numpy as np

from .actor_runtime import (
    ActorKnobs,
    OnlineSizePredictor,
    SizePredictor,
    WindowActorProvider,
)
from .expert_gate import ExpertGate
from .keys import (
    fcfs_key,
    mixture_cv,
    next_threshold,
    sjf_key,
    srpt_key,
    uniboost_decode_key,
    uniboost_key,
    v10_key,
)
from .queue import DynamicRequestQueue, _request_id

POLICIES = ("fcfs", "sjf", "srpt", "v10", "uniboost")
_PREEMPTIVE = ("srpt", "v10", "uniboost")
_HISTORY_WINDOWS = 64


def _positive(value, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out) or out <= 0.0:
        return float(default)
    return out


class PolicyController:
    """Key computation + window clock + preemption for one scheduler."""

    def __init__(self, policy: str, config: Mapping | None = None, *,
                 k: float = 1.0, rate: float = 250.0, hint: float = 1.0,
                 window_sec: float | None = None):
        config = dict(config or {})
        name = str(policy).strip().lower()
        if name not in POLICIES:
            raise ValueError(f"unknown scheduling policy {policy!r}; "
                             f"expected one of {POLICIES}")
        self.policy = name
        self.k = _positive(k, 1.0)
        self.rate = _positive(rate, 250.0)
        self.hint = float(hint)
        self.window_sec = _positive(
            window_sec if window_sec is not None else config.get("window_sec", 10.0),
            10.0)
        self.boost_scale = _positive(config.get("boost_scale", 1.0), 1.0)
        self.hysteresis = max(float(config.get("hysteresis", 0.1)), 0.0)
        self.memguard_bin = _positive(config.get("memguard_bin", 256.0), 256.0)
        self.use_memguard = bool(config.get("use_memguard", True))
        self.preempt_enabled = bool(config.get("preempt", True))
        self.max_boost = _positive(config.get("max_boost", 1e9), 1e9)
        quota_cfg = config.get("preempt_quota")
        self.preempt_quota_cfg = (
            int(quota_cfg) if quota_cfg is not None else None)

        predictor_spec = config.get("predictor_json")
        if predictor_spec is None:
            predictor_spec = config.get("predictor")
        predictor_mode = str(
            config.get("predictor_mode", "static") or "static").strip().lower()
        self.predictor: SizePredictor | OnlineSizePredictor | None = None
        self.predictor_mode: str | None = None
        if predictor_mode in ("online", "online_causal", "causal"):
            if predictor_spec is not None:
                raise ValueError(
                    "online predictor config must not include predictor_json")
            self.predictor = OnlineSizePredictor(
                max_model_len=config.get("predictor_max_model_len", 8192.0),
                bins=int(config.get("predictor_bins", 32)),
                fallback_tokens=config.get("predictor_fallback_tokens", 1.0),
                prior_weight=config.get("predictor_prior_weight", 1.0),
            )
            self.predictor_mode = "online_causal"
        elif predictor_mode in ("static", "static_table"):
            if predictor_spec is not None:
                self.predictor = SizePredictor.from_config(predictor_spec)
                self.predictor_mode = "static_table"
            elif self.policy in ("sjf", "srpt", "v10"):
                raise ValueError(
                    f"{self.policy} policy needs a size predictor config "
                    "(bin_edges/bin_means)")
        else:
            raise ValueError(f"unknown predictor_mode {predictor_mode!r}")

        self.gate = None
        self.phase_gate = None
        if "phase_gate" in config:
            from .phase_gate import PhaseGate
            if name != "v10" or "expert_gate" in config or predictor_mode != "online_causal":
                raise ValueError("phase_gate requires a standalone causal v10 controller")
            self.phase_gate = PhaseGate(config["phase_gate"], config["pool_role"])
            self.preempt_enabled = False
        if "expert_gate" in config:
            if name != "v10" or not isinstance(self.predictor, OnlineSizePredictor):
                raise ValueError("expert_gate requires v10 with the causal predictor")
            self.gate = ExpertGate(config["expert_gate"])
            self.preempt_enabled = False
        # Allow P's native DistBoost key to be paired with a separate D policy.
        self._boost_prefill = (self.phase_gate is not None and
                               self.phase_gate.role == "prefill" and
                               config["phase_gate"].get("prefill_uniboost", False))
        if self._boost_prefill and (self.phase_gate.mode != "arrival"
                                    or self.phase_gate.cross is None
                                    or self.phase_gate.batch is not None
                                    or self.phase_gate.admission is not None
                                    or "flip" in self.phase_gate.cross):
            raise ValueError("UniBoost prefill requires a dedicated PD ordering")
        self._boost_decode = self.phase_gate is not None and self.phase_gate.decode_event is not None
        self._track_uniboost = self._boost_decode or name == "uniboost" or self.gate is not None or self._boost_prefill

        # UNIBOOST gamma: paper-style per-window re-estimate from observed
        # service times (WindowGammaProvider, obs="service", eq9 variant).
        self._gamma_min = 1e-5
        self._gamma_max = 10.0
        self._gamma = 0.1
        self._gamma_beta = 0.2
        self._gamma_lookback = 12
        self._service_samples: list[float] = []
        self._service_windows: list[list[float]] = []
        self._attained_work: dict[str, float] = {}
        if self._track_uniboost:
            initial = float(config.get("gamma_initial", 0.1))
            self._gamma = min(max(initial, self._gamma_min),
                              self._gamma_max)
            self._gamma_beta = float(config.get("gamma_beta", 0.2))
            self._gamma_lookback = max(
                int(config.get("gamma_lookback", 12)), 1)

        self._provider: WindowActorProvider | None = None
        if self.policy == "v10" and self.phase_gate is None:
            npz = config.get("actor_npz")
            sidecar = config.get("actor_sidecar")
            if npz and sidecar:
                self._provider = WindowActorProvider(
                    config, window_sec=self.window_sec, k=self.k,
                    rate=self.rate, hint=self.hint)
            elif not any(key in config for key in ("gamma_fix", "cap", "tau")):
                raise ValueError(
                    "v10 policy needs actor_npz/actor_sidecar (or fixed "
                    "gamma_fix/cap/tau knobs)")

        self._now = 0.0
        self._next_boundary = self.window_sec
        self._window_samples: list[float] = []
        self._arrival_by_window: dict[int, int] = {}
        self._sample_windows: list[list[float]] = []
        self._arrival_windows: list[int] = []
        self.record_windows = bool(config.get("record_windows", False) or self._boost_prefill or self._boost_decode)
        self._window_records: list[dict] = []
        self._input_len: dict[str, int] = {}
        self._decode_entry: dict[str, float] = {}
        self._pred: dict[str, float] = {}
        self._attained: dict[str, float] = {}
        self._mem_next: dict[str, float] = {}
        self._running_seen: set[str] = set()
        self._quota_used = 0
        self._held_preempted: list = []
        self.windows_finalized = 0
        self.preemptions = 0
        self.decisions = 0
        self.last_error: str | None = None
        self._last_preempt: dict | None = None
        self._knobs = self._initial_knobs(config)

    # -- knobs --------------------------------------------------------------
    def _initial_knobs(self, config: Mapping) -> ActorKnobs:
        if self._provider is not None:
            try:
                self.decisions += 1
                return self._provider.decide([], [], now=0.0)
            except Exception as exc:  # keep serving if the actor chokes
                self.last_error = f"initial decide failed: {exc}"
        return ActorKnobs(
            preempt=bool(config.get("preempt", True)),
            preempt_quota=None,
            gamma=float(config.get("gamma_fix", 0.3)),
            cap=float(config.get("cap", 10.0)),
            tau=float(config.get("tau", 1.0)),
            t_est_s=1.0,
            mixture=None,
            features=np.zeros(1),
        )

    @property
    def knobs(self) -> ActorKnobs:
        return self._knobs

    @property
    def now(self) -> float:
        return self._now

    def make_queue(self) -> DynamicRequestQueue:
        return DynamicRequestQueue(self)

    # -- virtual clock / windows -------------------------------------------
    def note_virtual_time(self, now: float) -> None:
        try:
            value = float(now)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value) or value < self._now:
            return
        self._now = value
        self._advance_windows()

    def _advance_windows(self) -> None:
        while self._now + 1e-12 >= self._next_boundary:
            self._finalize_window()
            self._next_boundary += self.window_sec

    def _finalize_window(self) -> None:
        if (self.phase_gate is not None and self.phase_gate.joint is not None
                and self.phase_gate.role == "decode"):
            self.phase_gate.joint.boundary(self.phase_gate.estimator)
        if self._boost_decode:
            self.phase_gate.decode_event.boundary(self.phase_gate.estimator)
        self.windows_finalized += 1
        samples = len(self._window_samples)
        arrivals = self._arrival_by_window.pop(self.windows_finalized - 1, 0)
        self._sample_windows.append(self._window_samples)
        self._arrival_windows.append(arrivals)
        self._window_samples = []
        self._quota_used = 0
        if self._track_uniboost:
            self._update_uniboost_gamma()
        if len(self._sample_windows) > _HISTORY_WINDOWS:
            drop = len(self._sample_windows) - _HISTORY_WINDOWS
            del self._sample_windows[:drop]
            del self._arrival_windows[:drop]
        if self._provider is not None:
            try:
                self.decisions += 1
                self._knobs = self._provider.decide(
                    [np.asarray(s, dtype=float) for s in self._sample_windows],
                    list(self._arrival_windows),
                    now=self._now)
                self.last_error = None
            except Exception as exc:
                self.last_error = f"window decide failed: {exc}"
        if self.record_windows:
            self._record_window(samples, arrivals)

    def _update_uniboost_gamma(self) -> None:
        """eq9 tail-slope gamma from pooled service-time samples."""
        self._service_windows.append(self._service_samples)
        self._service_samples = []
        if len(self._service_windows) > self._gamma_lookback:
            del self._service_windows[:-self._gamma_lookback]
        pooled = [value for window in self._service_windows
                  for value in window]
        if len(pooled) < 2:
            return
        q_low, q_high = np.quantile(pooled, [0.95, 0.99])
        delta = max(float(q_high) - float(q_low), 1e-9)
        estimate = math.log(5.0) / delta
        smoothed = ((1.0 - self._gamma_beta) * self._gamma
                    + self._gamma_beta * estimate)
        self._gamma = min(max(smoothed, self._gamma_min), self._gamma_max)

    def _record_window(self, samples: int, arrivals: int) -> None:
        knobs = self._knobs
        features = getattr(knobs, "features", None)
        vector = None if features is None else np.asarray(features).ravel()
        self._window_records.append({
            "window": self.windows_finalized - 1,
            "t": float(self.windows_finalized * self.window_sec),
            "arrivals": int(arrivals),
            "samples": int(samples),
            "preempt": bool(knobs.preempt) and self.preempt_enabled,
            "gamma": float(self._gamma if self.policy == "uniboost" or self._boost_prefill or self._boost_decode else knobs.gamma),
            **({"gamma_samples": sum(map(len, self._service_windows))}
               if self.policy == "uniboost" or self._boost_prefill or self._boost_decode else {}),
            "cap": float(knobs.cap),
            "tau": float(knobs.tau),
            "t_est_s": float(knobs.t_est_s),
            "features": (
                [float(value) for value in vector]
                if vector is not None and vector.size > 1 else None),
        })
        if len(self._window_records) > _HISTORY_WINDOWS:
            del self._window_records[:-_HISTORY_WINDOWS]

    # -- observations -------------------------------------------------------
    def note_arrival(self, request, now: float | None = None) -> None:
        if now is not None:
            self.note_virtual_time(now)
        rid = _request_id(request)
        if rid not in self._input_len:
            self._input_len[rid] = _prompt_len(request)
        arrival = _finite_time(
            getattr(request, "arrival_time", self._now), self._now)
        if self._track_uniboost:
            length = self._input_len[rid]
            if (rid not in self._decode_entry and length > 0
                    and self._progress_tokens(request) >= length):
                # Decode-only / PD destination pools hand us requests whose
                # prompt KV is already complete at admission.
                self._decode_entry[rid] = arrival
        index = int(max(arrival, 0.0) // self.window_sec)
        index = min(index, self.windows_finalized)
        self._arrival_by_window[index] = (
            self._arrival_by_window.get(index, 0) + 1)

    def note_completion(self, request_id: str, output_tokens: float,
                        now: float | None = None) -> None:
        rid = str(request_id)
        try:
            sample = float(output_tokens)
        except (TypeError, ValueError):
            sample = 0.0
        if math.isfinite(sample) and sample > 0.0:
            self._window_samples.append(sample)
            input_len = self._input_len.get(rid)
            if self.phase_gate is not None:
                self.phase_gate.observe(input_len, sample)
            if (isinstance(self.predictor, OnlineSizePredictor)
                    and input_len is not None and input_len > 0):
                self.predictor.observe(input_len, sample)
            if self._track_uniboost:
                total_tokens = float(input_len or 0) + sample
                self._service_samples.append(
                    total_tokens / max(self.rate, 1e-12))
        self.forget(rid)
        if now is not None:
            self.note_virtual_time(now)

    def forget(self, request_id: str) -> None:
        rid = str(request_id)
        self._input_len.pop(rid, None)
        self._decode_entry.pop(rid, None)
        self._pred.pop(rid, None)
        self._attained.pop(rid, None)
        self._attained_work.pop(rid, None)
        self._mem_next.pop(rid, None)
        self._running_seen.discard(rid)

    def _input_tokens(self, request) -> int:
        rid = _request_id(request)
        length = self._input_len.get(rid)
        if length is None:
            length = _prompt_len(request)
            self._input_len[rid] = length
        return length

    def _pred_total(self, request) -> float:
        rid = _request_id(request)
        if isinstance(self.predictor, OnlineSizePredictor):
            return float(self.predictor.predict(self._input_tokens(request)))
        pred = self._pred.get(rid)
        if pred is None:
            pred = float(self.predictor.predict(self._input_tokens(request)))
            self._pred[rid] = pred
        return pred

    def _attained_resp(self, request) -> float:
        """Response tokens processed so far (prompt tokens excluded)."""
        rid = _request_id(request)
        computed = float(getattr(request, "num_computed_tokens", 0) or 0)
        current = max(computed - float(self._input_tokens(request)), 0.0)
        return max(self._attained.get(rid, 0.0), current)

    def _attained_work_tokens(self, request) -> float:
        """Total work tokens processed (prompt + response), vLLM's clock."""
        rid = _request_id(request)
        computed = float(getattr(request, "num_computed_tokens", 0) or 0)
        return max(self._attained_work.get(rid, 0.0), computed)

    def _progress_tokens(self, request) -> float:
        rid = _request_id(request)
        computed = float(getattr(request, "num_computed_tokens", 0) or 0)
        return max(self._attained_work.get(rid, 0.0), computed)

    def _mark_decode_entry(self, request) -> float:
        rid = _request_id(request)
        entry = self._decode_entry.get(rid)
        if entry is None:
            arrival = _finite_time(
                getattr(request, "arrival_time", self._now), self._now)
            entry = max(arrival, self._now)
            self._decode_entry[rid] = entry
        return entry

    def _is_decode_phase(self, request) -> bool:
        rid = _request_id(request)
        if rid in self._decode_entry:
            return True
        length = self._input_tokens(request)
        if length > 0 and self._progress_tokens(request) >= length:
            self._mark_decode_entry(request)
            return True
        return False

    # -- keys ---------------------------------------------------------------
    def key(self, request) -> float:
        if self.phase_gate is not None and self.phase_gate.ranks:
            return float(self.phase_gate.ranks.get(_request_id(request), math.inf))
        ordering = self.gate.action if self.gate is not None else self.policy
        arrival = _finite_time(getattr(request, "arrival_time", 0.0), 0.0)
        if self._boost_prefill or self._boost_decode:
            ordering = "uniboost"
        elif ordering == "fcfs" or self.phase_gate is not None:
            return fcfs_key(arrival)
        if ordering == "uniboost":
            if self._is_decode_phase(request):
                return uniboost_decode_key(
                    self._decode_entry[_request_id(request)])
            return uniboost_key(
                arrival, float(self._input_tokens(request)),
                gamma=self._gamma, rate=self.rate,
                bin_size=self.memguard_bin,
                boost_scale=self.boost_scale, max_boost=self.max_boost,
                memguard=self.use_memguard)
        pred = self._pred_total(request)
        if ordering == "sjf":
            return sjf_key(pred)
        attained = self._attained_resp(request)
        if ordering == "srpt":
            return srpt_key(pred, attained)
        knobs = self._knobs
        return v10_key(
            arrival, knobs.mixture, attained, pred,
            gamma=knobs.gamma, cap=knobs.cap, tau=knobs.tau,
            rate=self.rate, boost_scale=self.boost_scale)

    # -- scheduling hooks ---------------------------------------------------
    def before_schedule(self, scheduler) -> None:
        self._advance_windows()
        running = list(getattr(scheduler, "running", ()) or ())
        self._sync_running(running)
        if self.phase_gate is not None:
            self.phase_gate.decide(self, scheduler.waiting, running)
        if self.gate is not None:
            self.gate.decide(self, scheduler.waiting, running)
        self._maybe_preempt(scheduler, running)

    def release_held(self, scheduler) -> None:
        """Queue preempted victims only after the native step was decided.

        A victim re-admitted within the same ``schedule()`` call would break
        uni3sim's computed-token regression check, so victims are withheld
        from ``waiting`` until the step output is final.
        """
        if not self._held_preempted:
            return
        for victim in self._held_preempted:
            scheduler.waiting.prepend_request(victim)
        self._held_preempted = []

    def _sync_running(self, running) -> None:
        seen: set[str] = set()
        for request in running:
            rid = _request_id(request)
            seen.add(rid)
            attained = self._attained_resp(request)
            if attained > self._attained.get(rid, 0.0):
                self._attained[rid] = attained
            if self._track_uniboost:
                work = self._attained_work_tokens(request)
                if work > self._attained_work.get(rid, 0.0):
                    self._attained_work[rid] = work
                length = self._input_tokens(request)
                if (rid not in self._decode_entry and length > 0
                        and work >= length):
                    self._mark_decode_entry(request)
                gate_attained = work
            else:
                gate_attained = attained
            if rid not in self._running_seen:
                self._mem_next[rid] = next_threshold(
                    gate_attained, self.memguard_bin)
        self._running_seen = seen

    def _maybe_preempt(self, scheduler, running) -> None:
        if self.policy not in _PREEMPTIVE or not self.preempt_enabled:
            return
        knobs = self._knobs
        if self.policy in ("v10", "uniboost"):
            if self.policy == "v10" and not knobs.preempt:
                return
            quota = knobs.preempt_quota if self.policy == "v10" else None
            if self.preempt_quota_cfg is not None:
                quota = (self.preempt_quota_cfg if quota is None
                         else min(quota, self.preempt_quota_cfg))
            if quota is not None and self._quota_used >= quota:
                return
        waiting = getattr(scheduler, "waiting", None)
        if waiting is None or len(waiting) == 0 or not running:
            return
        best_wait = min(waiting, key=self.key)
        wait_key = self.key(best_wait)
        victim = None
        victim_key = -math.inf
        victim_attained = 0.0
        for request in running:
            if self.policy == "uniboost":
                # DistBoost serves decode FCFS: never preempt a decoding
                # request; prefill ordering may only displace other prefills.
                if self._is_decode_phase(request):
                    continue
                attained = self._attained_work_tokens(request)
            else:
                attained = self._attained_resp(request)
            if attained <= 0.0:
                continue
            if self.use_memguard:
                rid = _request_id(request)
                mem_next = self._mem_next.get(rid)
                if mem_next is not None and attained + 1e-9 < mem_next:
                    continue
            request_key = self.key(request)
            if request_key > victim_key:
                victim, victim_key, victim_attained = request, request_key, attained
        if victim is None:
            return
        margin = (self.hysteresis if self.policy in ("v10", "uniboost")
                  else 1e-12)
        if not wait_key < victim_key - margin:
            return
        self._preempt(scheduler, victim, victim_attained)
        self._quota_used += 1
        self.preemptions += 1
        self._last_preempt = {
            "victim": _request_id(victim),
            "replacement": _request_id(best_wait),
            "victim_key": victim_key,
            "replacement_key": wait_key,
        }

    def _preempt(self, scheduler, victim, victim_attained: float) -> None:
        try:
            from vllm.v1.request import RequestStatus
            preempted = RequestStatus.PREEMPTED
        except Exception:  # pragma: no cover - offline tests without vLLM
            preempted = "PREEMPTED"
        rid = _request_id(victim)
        self._attained[rid] = max(
            self._attained.get(rid, 0.0), victim_attained,
            self._attained_resp(victim))
        if self.policy == "uniboost":
            self._attained_work[rid] = max(
                self._attained_work.get(rid, 0.0), victim_attained)
        scheduler.running.remove(victim)
        scheduler.kv_cache_manager.free(victim)
        scheduler.encoder_cache_manager.free(victim)
        victim.status = preempted
        victim.num_computed_tokens = 0
        if getattr(scheduler, "log_stats", False):
            try:
                from vllm.v1.engine import EngineCoreEventType
                victim.record_event(EngineCoreEventType.PREEMPTED, time.monotonic())
            except Exception:
                pass
        self._held_preempted.append(victim)
        self._mem_next.pop(rid, None)
        self._running_seen.discard(rid)

    # -- diagnostics --------------------------------------------------------
    def stats(self) -> dict:
        knobs = self._knobs
        mixture = knobs.mixture
        uniboost = self.policy == "uniboost" or self._boost_prefill or self._boost_decode
        stats = {
            "policy": self.policy,
            "predictor_mode": self.predictor_mode,
            "windows_finalized": self.windows_finalized,
            "decisions": self.decisions,
            "preemptions": self.preemptions,
            "quota_used": self._quota_used,
            "preempt": bool(knobs.preempt),
            "preempt_quota": knobs.preempt_quota,
            "gamma": float(self._gamma if uniboost else knobs.gamma),
            "cap": None if uniboost else float(knobs.cap),
            "tau": None if uniboost else float(knobs.tau),
            "t_est_s": float(knobs.t_est_s),
            "mixture_mean_tokens": (
                float(mixture.total_mean_tokens()) if mixture is not None else None),
            "mixture_cv": mixture_cv(mixture),
            "window_sec": self.window_sec,
            "k": self.k,
            "rate": self.rate,
            "last_preempt": self._last_preempt,
            "last_error": self.last_error,
        }
        if isinstance(self.predictor, OnlineSizePredictor):
            stats["predictor"] = self.predictor.stats()
        if self.gate is not None:
            stats["expert_gate"] = self.gate.stats()
            stats["preempt"] = False
        if self.phase_gate is not None:
            stats["phase_gate"] = self.phase_gate.stats()
            if self._boost_prefill:
                stats["phase_gate"]["prefill_uniboost"] = True
            stats["preempt"] = False
            stats["decisions"] = sum(self.phase_gate.counts.values())
        if self.record_windows:
            stats["window_records"] = list(self._window_records)
        return stats


def _finite_time(value, fallback: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return out if math.isfinite(out) else float(fallback)


def _prompt_len(request) -> int:
    tokens = getattr(request, "prompt_token_ids", None)
    if tokens is None:
        return 0
    try:
        return int(len(tokens))
    except TypeError:
        return 0
