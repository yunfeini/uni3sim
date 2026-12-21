"""Online per-window actor provider for the v10 scheduler policy.

Assembles the 147-dim observation from the last eight completed windows,
runs the vendored compact actor, and decodes the four action coordinates
into ``(preempt, gamma, cap, tau)`` exactly like the DBS benchmark did
(``decode_action`` knobs mode + ``v10_knobs_from_weights`` with ``geo=True``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .actor_np import load_actor_bundle
from .features_np import FeatureBuilder, FeatureConfig, apply_normalizer
from .gauss8_np import Gauss8Mixture

_LN_GAMMA_LO = math.log(0.05)
_LN_GAMMA_HI = math.log(5.0)
_LN_CAP_HI = math.log(1e4)
_LN_TAU_LO = math.log(0.1)
_LN_TAU_HI = math.log(10.0)


def v10_knobs_from_weights(w, t_est_s: float) -> tuple[float, float, float]:
    """Geometric action-coordinate mapping used by the knobs control mode."""
    w = np.asarray(w, dtype=float)
    gamma = math.exp(0.5 * (_LN_GAMMA_HI + _LN_GAMMA_LO)
                     + 0.5 * (_LN_GAMMA_HI - _LN_GAMMA_LO) * w[0])
    cap = math.exp(0.5 * _LN_CAP_HI + 0.5 * _LN_CAP_HI * w[1])
    tau_mult = math.exp(0.5 * (_LN_TAU_HI + _LN_TAU_LO)
                        + 0.5 * (_LN_TAU_HI - _LN_TAU_LO) * w[2])
    return gamma, cap, tau_mult * max(float(t_est_s), 1e-6)


class SizePredictor:
    """32-bin E[resp|req] quantile predictor (DBS bench contract)."""

    def __init__(self, bin_edges, bin_means):
        self.bin_edges = np.asarray(bin_edges, dtype=float).ravel()
        self.bin_means = np.asarray(bin_means, dtype=float).ravel()
        if self.bin_edges.size != self.bin_means.size + 1:
            raise ValueError("predictor needs len(bin_edges) == len(bin_means) + 1")
        if not np.all(np.diff(self.bin_edges) > 0):
            raise ValueError("predictor bin edges must be strictly increasing")
        if not np.all(np.isfinite(self.bin_means)):
            raise ValueError("predictor bin means must be finite")

    def predict(self, input_tokens: float) -> float:
        index = int(np.searchsorted(self.bin_edges, float(input_tokens),
                                    side="right") - 1)
        index = min(max(index, 0), self.bin_means.size - 1)
        return float(self.bin_means[index])

    @classmethod
    def from_config(cls, spec) -> "SizePredictor":
        if isinstance(spec, (str, Path)):
            import json
            spec = json.loads(Path(spec).read_text())
        if not isinstance(spec, dict):
            raise TypeError("predictor config must be a mapping or JSON path")
        return cls(spec["bin_edges"], spec["bin_means"])


class OnlineSizePredictor:
    """Causal E[response|input] table learned only from completed requests."""

    def __init__(self, *, max_model_len: float = 8192.0, bins: int = 32,
                 fallback_tokens: float = 1.0, prior_weight: float = 1.0):
        if int(bins) < 1:
            raise ValueError("predictor bin count must be >= 1")
        limit = float(max_model_len)
        if not math.isfinite(limit) or limit < 2.0:
            raise ValueError("predictor max_model_len must be >= 2")
        self.bin_edges = np.geomspace(1.0, limit, int(bins) + 1)
        self._bin_counts = np.zeros(int(bins), dtype=float)
        self._bin_sums = np.zeros(int(bins), dtype=float)
        self._global_error = 0.
        self._conditional_error = 0.
        self._total_count = 0.0
        self._total_sum = 0.0
        self.fallback_tokens = max(float(fallback_tokens), 1e-9)
        self.prior_weight = max(float(prior_weight), 0.0)

    def _index(self, input_tokens: float) -> int:
        value = float(input_tokens)
        if not math.isfinite(value):
            value = float(self.bin_edges[0])
        index = int(np.searchsorted(self.bin_edges, value, side="right") - 1)
        return min(max(index, 0), self._bin_counts.size - 1)

    def predict(self, input_tokens: float) -> float:
        global_mean = (self._total_sum / self._total_count
                       if self._total_count > 0.0 else self.fallback_tokens)
        index = self._index(input_tokens)
        count = float(self._bin_counts[index])
        if count <= 0.0:
            return float(global_mean)
        total = float(self._bin_sums[index])
        if self.prior_weight > 0.0:
            return float((total + self.prior_weight * global_mean)
                         / (count + self.prior_weight))
        return float(total / count)

    def observe(self, input_tokens: float, output_tokens: float) -> None:
        try:
            inp = float(input_tokens)
            out = float(output_tokens)
        except (TypeError, ValueError):
            return
        if not math.isfinite(inp) or not math.isfinite(out) or out <= 0.0:
            return
        index = self._index(inp)
        # Score the new completion before it can influence either predictor.
        if self._total_count:
            self._global_error += abs(out - self._total_sum / self._total_count)
            self._conditional_error += abs(out - self.predict(inp))
        self._bin_counts[index] += 1.0
        self._bin_sums[index] += out
        self._total_count += 1.0
        self._total_sum += out

    def beats_global(self) -> bool:
        return self._total_count >= 9 and self._conditional_error < self._global_error

    def stats(self) -> dict:
        return {
            "mode": "online_causal",
            "conditional_mae": self._conditional_error / max(self._total_count - 1., 1.),
            "global_mae": self._global_error / max(self._total_count - 1., 1.),
            "observations": int(self._total_count),
            "mean_output_tokens": (
                self._total_sum / self._total_count
                if self._total_count > 0.0 else None),
            "bins": int(self._bin_counts.size),
            "nonempty_bins": int((self._bin_counts > 0.0).sum()),
            "max_model_len": float(self.bin_edges[-1]),
        }


@dataclass(frozen=True)
class ActorKnobs:
    preempt: bool
    preempt_quota: int | None
    gamma: float
    cap: float
    tau: float
    t_est_s: float
    mixture: Gauss8Mixture | None
    features: np.ndarray = field(repr=False)


class WindowActorProvider:
    """Runs the actor once per stats window from observable history."""

    def __init__(self, config: dict, *, window_sec: float, k: float,
                 rate: float, hint: float = 1.0):
        cfg = dict(config)
        npz = cfg.get("actor_npz")
        sidecar = cfg.get("actor_sidecar")
        if not npz or not sidecar:
            raise ValueError("v10 policy needs actor_npz and actor_sidecar")
        if not Path(npz).is_file():
            raise ValueError(f"actor npz not found: {npz}")
        if not Path(sidecar).is_file():
            raise ValueError(f"actor sidecar not found: {sidecar}")
        self.actor, sidecar_data, self.feature_mean, self.feature_std = (
            load_actor_bundle(npz, sidecar))
        self.feature_config = FeatureConfig(**sidecar_data["feature_config"])
        self.builder = FeatureBuilder(self.feature_config)
        if self.builder.dim != int(sidecar_data["input_dim"]):
            raise ValueError(
                "feature builder dim disagrees with the checkpoint: "
                f"{self.builder.dim} != {sidecar_data['input_dim']}")
        actor_cfg = sidecar_data.get("config", {})
        self.control_mode = str(actor_cfg.get("control_mode", "knobs"))
        quota_max = actor_cfg.get("preempt_quota_max")
        self.preempt_quota_max = None if quota_max is None else int(quota_max)
        self.hysteresis = float(actor_cfg.get("hysteresis", 0.1))
        self.window_sec = float(window_sec)
        self.k = float(k)
        self.rate = float(rate)
        self.hint = float(hint)
        self._fixed_gamma = cfg.get("gamma_fix")
        self._fixed_cap = cfg.get("cap")
        self._fixed_tau = cfg.get("tau")

    def decide(self, sample_windows, arrival_counts, now: float) -> ActorKnobs:
        feats, mixture = self.builder.build_with_gauss8(
            list(sample_windows), list(arrival_counts), now=now, k=self.k,
            rate=self.rate, window_sec=self.window_sec, gauss8=None)
        x = np.clip(
            apply_normalizer(feats, self.feature_mean, self.feature_std),
            -8.0, 8.0)
        t_est = self.builder.service_scale_seconds(feats, self.rate)
        if self._fixed_gamma is not None:
            gamma = float(self._fixed_gamma)
            cap = float(self._fixed_cap if self._fixed_cap is not None else 1e4)
            tau = float(self._fixed_tau if self._fixed_tau is not None else t_est)
            return ActorKnobs(preempt=True, preempt_quota=None, gamma=gamma,
                              cap=cap, tau=tau, t_est_s=t_est,
                              mixture=mixture, features=x)
        action = np.asarray(
            self.actor.mean_action(x[None, :], hint=[self.hint])[0],
            dtype=np.float64)
        if self.control_mode == "knobs":
            logit0 = float(action[0])
            if self.preempt_quota_max is None:
                preempt, quota = logit0 > 0.0, None
            else:
                quota = int(round(
                    self.preempt_quota_max / (1.0 + math.exp(-logit0))))
                preempt = quota > 0
            positions = np.tanh(np.clip(action[1:4], -6.0, 6.0))
        else:
            import numpy as _np
            raw = np.clip(action[1:4], -6.0, 6.0)
            norm = float(np.linalg.norm(raw))
            if not np.isfinite(norm) or norm <= 1e-9:
                raw = np.asarray([1.0, 0.0, 0.0])
            else:
                raw = raw / norm
            preempt, quota = float(action[0]) > 0.0, None
            positions = raw
        gamma, cap, tau = v10_knobs_from_weights(positions, t_est)
        return ActorKnobs(preempt=preempt, preempt_quota=quota, gamma=gamma,
                          cap=cap, tau=tau, t_est_s=t_est, mixture=mixture,
                          features=x)
