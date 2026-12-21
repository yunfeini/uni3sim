"""147-dim observable-history features (numpy port).

Vendored from DBS ``src/dbs/nn/features.py``; names, order and counts are
kept byte-for-byte identical to the trained actor's layout.  The builder
only sees completed service samples from past windows plus arrival counts,
the window clock, ``k`` and the per-server token rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .gauss8_np import (
    Gauss8Mixture,
    fallback_gauss8,
    fit_gauss8,
    mixture_log_quantiles,
)

_QUANTILES = (0.25, 0.5, 0.9, 0.95, 0.99)
_DELTA_Q = (1, 2, 3, 4)
_SHAPE_LEVELS = (0.5, 0.9, 0.99, 0.999)
_SHAPE_GAPS = tuple(
    math.log(p / (1.0 - p)) for p in _SHAPE_LEVELS
)
_SHAPE_GAPS = tuple(
    _SHAPE_GAPS[i] - _SHAPE_GAPS[i - 1] for i in range(1, len(_SHAPE_GAPS))
)
_SHAPE_NAMES = (
    "win0_log_q999",
    "shape_slope_50_90",
    "shape_slope_90_99",
    "shape_slope_99_999",
    "pooled_log_q999",
    "pooled_slope_50_90",
    "pooled_slope_90_99",
    "pooled_slope_99_999",
)
_CV_NAMES = (
    "win_log_q90_q50",
    "win_log_q99_q50",
    "win_log_q999_q95",
    "pooled_log_q90_q50",
    "pooled_log_q99_q50",
    "pooled_log_q999_q95",
    "win_log_std",
    "pooled_log_std",
)
_GAUSS8_NAMES = tuple(
    [f"gauss8_mean_{i}" for i in range(8)]
    + [f"gauss8_logvar_{i}" for i in range(8)]
)
_GAUSS8_CONF_NAMES = tuple(f"gauss8_conf_{i}" for i in range(8))
_GAUSS8_RAW_NAMES = tuple(f"gauss8_raw_mean_{i}" for i in range(8))
_EST_Q_LEVELS = (0.25, 0.5, 0.9, 0.95, 0.99, 0.999)
_EST_Q_LABELS = ("25", "50", "90", "95", "99", "999")
_EST_Q_LOGITS = tuple(math.log(p / (1.0 - p)) for p in _EST_Q_LEVELS)
_EST_Q_GAPS = tuple(
    _EST_Q_LOGITS[i + 1] - _EST_Q_LOGITS[i] for i in range(len(_EST_Q_LOGITS) - 1)
)
_EST_Q_NAMES = tuple(f"est_log_q{label}" for label in _EST_Q_LABELS)
_EST_SLOPE_NAMES = tuple(
    f"est_slope_{lo}_{hi}"
    for lo, hi in zip(_EST_Q_LABELS[:-1], _EST_Q_LABELS[1:])
)


def quantile_slopes(log_quantiles, levels=_SHAPE_LEVELS) -> list[float]:
    """Normalised slopes ``d log q / d logit(p)`` of a piecewise-linear fit."""
    values = np.asarray(log_quantiles, dtype=float).ravel()
    if values.size != len(levels):
        raise ValueError(f"expected {len(levels)} log-quantiles, got {values.size}")
    if levels is _SHAPE_LEVELS:
        gaps = _SHAPE_GAPS
    elif levels is _EST_Q_LEVELS:
        gaps = _EST_Q_GAPS
    else:
        logits = [math.log(p / (1.0 - p)) for p in levels]
        gaps = tuple(logits[i + 1] - logits[i] for i in range(len(logits) - 1))
    if np.any(~np.isfinite(values)):
        return [0.0] * len(gaps)
    diffs = np.diff(values)
    return [float(diff / gap) for diff, gap in zip(diffs, gaps)]


@dataclass(frozen=True)
class FeatureConfig:
    lookback: int = 8
    period_sec: float = 300.0
    shape_features: bool = False
    cv_features: bool = False
    gauss8_features: bool = False
    gauss8_confidence: bool = False
    estimator_quantiles: bool = False
    include_k: bool = True


class FeatureBuilder:
    def __init__(self, config: FeatureConfig | None = None):
        self.config = config or FeatureConfig()
        if self.config.lookback < 2:
            raise ValueError("lookback must be >= 2")
        if self.config.gauss8_confidence and not self.config.gauss8_features:
            raise ValueError("gauss8_confidence requires gauss8_features")
        if self.config.estimator_quantiles and not self.config.gauss8_features:
            raise ValueError("estimator_quantiles requires gauss8_features")
        self.dim = 9 * self.config.lookback + (17 if self.config.include_k else 16)
        if self.config.shape_features:
            self.dim += len(_SHAPE_NAMES)
        if self.config.cv_features:
            self.dim += len(_CV_NAMES)
        if self.config.gauss8_features:
            self.dim += len(_GAUSS8_NAMES)
        if self.config.gauss8_confidence:
            self.dim += len(_GAUSS8_CONF_NAMES)
        if self.config.estimator_quantiles:
            self.dim += (
                len(_GAUSS8_RAW_NAMES) + len(_EST_Q_NAMES) + len(_EST_SLOPE_NAMES)
            )

    def names(self) -> list[str]:
        out: list[str] = []
        for k in range(self.config.lookback):
            out += [
                f"win{k}_log1p_arrivals",
                f"win{k}_log1p_completions",
                f"win{k}_missing",
                *(f"win{k}_log_q{int(q * 100)}" for q in _QUANTILES),
                f"win{k}_mean_log_service",
            ]
        out += [
            "delta_log_q50",
            "delta_log_q90",
            "delta_log_q95",
            "delta_log_q99",
            "pooled_mean_log",
            "pooled_log_q50",
            "pooled_log_q90",
            "pooled_log_q99",
            "rho_hat",
            "arrival_trend",
            "completion_trend",
            "log_mean_service",
            *(["k"] if self.config.include_k else []),
            "log_rate",
            "log_window",
            "phase_sin",
            "phase_cos",
        ]
        if self.config.shape_features:
            out += list(_SHAPE_NAMES)
        if self.config.cv_features:
            out += list(_CV_NAMES)
        if self.config.gauss8_features:
            out += list(_GAUSS8_NAMES)
        if self.config.gauss8_confidence:
            out += list(_GAUSS8_CONF_NAMES)
        if self.config.estimator_quantiles:
            out += list(_GAUSS8_RAW_NAMES)
            out += list(_EST_Q_NAMES)
            out += list(_EST_SLOPE_NAMES)
        assert len(out) == self.dim
        return out

    def build(
        self,
        sample_windows: Sequence[np.ndarray],
        arrival_counts: Sequence[float],
        now: float,
        k: float,
        rate: float,
        window_sec: float,
        gauss8: Gauss8Mixture | None = None,
    ) -> np.ndarray:
        return self.build_with_gauss8(
            sample_windows, arrival_counts, now, k, rate, window_sec, gauss8=gauss8
        )[0]

    def build_with_gauss8(
        self,
        sample_windows: Sequence[np.ndarray],
        arrival_counts: Sequence[float],
        now: float,
        k: float,
        rate: float,
        window_sec: float,
        gauss8: Gauss8Mixture | None = None,
    ) -> tuple[np.ndarray, Gauss8Mixture | None]:
        L = self.config.lookback
        samples = list(sample_windows)[-L:]
        arrivals = list(arrival_counts)[-L:]
        pad_s = L - len(samples)
        pad_a = L - len(arrivals)
        samples = [np.empty(0)] * pad_s + samples
        arrivals = [0.0] * pad_a + arrivals

        feats: list[float] = []
        prev_q = np.zeros(len(_QUANTILES))
        prev_mean = 0.0
        window_q = np.zeros((L, len(_QUANTILES)))
        window_n = np.zeros(L)
        shape_features = bool(self.config.shape_features)
        cv_features = bool(self.config.cv_features)
        shape_levels = shape_features or cv_features
        prev_shape_q = np.zeros(len(_SHAPE_LEVELS))
        last_shape_q = prev_shape_q
        last_std = 0.0
        for i, (raw, arr_count) in enumerate(zip(samples, arrivals)):
            arr = np.asarray(raw, dtype=float)
            arr = arr[np.isfinite(arr) & (arr > 0.0)]
            n = arr.size
            window_n[i] = n
            if n >= 4:
                log_arr = np.log(arr)
                lq = np.quantile(log_arr, _QUANTILES)
                mean_log = float(np.mean(log_arr))
                missing = 0.0
                if shape_levels:
                    prev_shape_q = np.quantile(log_arr, _SHAPE_LEVELS)
                    last_shape_q = prev_shape_q
                last_std = float(np.std(log_arr))
            else:
                lq = prev_q
                mean_log = prev_mean
                missing = 1.0
            prev_q, prev_mean = lq, mean_log
            window_q[i] = lq
            feats += [
                math.log1p(max(float(arr_count), 0.0)),
                math.log1p(n),
                missing,
                *map(float, lq),
                mean_log,
            ]

        all_samples = [np.asarray(s, dtype=float) for s in samples]
        pooled = np.concatenate(all_samples) if all_samples else np.empty(0)
        pooled = pooled[np.isfinite(pooled) & (pooled > 0.0)]
        if pooled.size >= 4:
            pl = np.log(pooled)
            pq = np.quantile(pl, _QUANTILES)
            pmean = float(np.mean(pl))
            pooled_shape_q = np.quantile(pl, _SHAPE_LEVELS)
            pooled_std = float(np.std(pl))
        else:
            pq = prev_q
            pmean = prev_mean
            pooled_shape_q = last_shape_q
            pooled_std = last_std

        delta = [float(window_q[-1][j] - window_q[-2][j]) for j in _DELTA_Q]
        n_last = float(window_n[-1])
        n_prev = float(window_n[-2])
        arr_last = float(arrivals[-1])
        arr_prev = float(arrivals[-2])
        q50, q90 = float(window_q[-1][1]), float(window_q[-1][2])
        sigma_log = max((q90 - q50) / 1.2815515655446004, 0.05)
        mean_service = math.exp(pmean + 0.5 * sigma_log**2) if pooled.size >= 4 else 0.0
        lam = max(arr_last, 0.0) / max(float(window_sec), 1e-9)
        rho = lam * mean_service / max(float(k) * float(rate), 1e-9)
        rho = float(np.clip(rho, 0.0, 3.0))

        period = float(self.config.period_sec)
        if period > 0:
            phase = 2.0 * math.pi * (float(now) % period) / period
            sin_p, cos_p = math.sin(phase), math.cos(phase)
        else:
            sin_p = cos_p = 0.0

        feats += delta + [
            pmean,
            float(pq[1]),
            float(pq[2]),
            float(pq[4]),
            rho,
            math.log1p(max(arr_last, 0.0)) - math.log1p(max(arr_prev, 0.0)),
            math.log1p(n_last) - math.log1p(n_prev),
            math.log1p(max(mean_service, 0.0)),
            *([float(k)] if self.config.include_k else []),
            math.log(max(float(rate), 1e-9)),
            math.log(max(float(window_sec), 1e-9)),
            sin_p,
            cos_p,
        ]
        if shape_features:
            feats += [
                float(last_shape_q[-1]),
                *quantile_slopes(last_shape_q),
                float(pooled_shape_q[-1]),
                *quantile_slopes(pooled_shape_q),
            ]
        if cv_features:
            win_q95 = float(window_q[-1][3])
            pooled_q95 = float(pq[3])
            feats += [
                float(window_q[-1][2] - window_q[-1][1]),
                float(window_q[-1][4] - window_q[-1][1]),
                float(last_shape_q[-1] - win_q95),
                float(pq[2] - pq[1]),
                float(pq[4] - pq[1]),
                float(pooled_shape_q[-1] - pooled_q95),
                float(last_std),
                float(pooled_std),
            ]
        if self.config.gauss8_features:
            if gauss8 is None:
                try:
                    gauss8 = (
                        fit_gauss8(pooled, free_weights=self.config.gauss8_confidence)
                        if pooled.size >= 8
                        else fallback_gauss8(pooled)
                    )
                except (ValueError, RuntimeError, FloatingPointError):
                    gauss8 = fallback_gauss8(pooled)
            gauss8 = gauss8.sorted_by_mean()
            center = float(pmean) if np.isfinite(pmean) else float(np.mean(gauss8.means))
            feats += [float(m - center) for m in gauss8.means]
            feats += [math.log(max(float(v), 1e-8)) for v in gauss8.variances]
            if self.config.gauss8_confidence:
                feats += [float(w) for w in gauss8.weights]
            if self.config.estimator_quantiles:
                feats += [float(m) for m in gauss8.means]
                est_q = mixture_log_quantiles(
                    gauss8.means, gauss8.variances, gauss8.weights, _EST_Q_LEVELS
                )
                feats += [float(q) for q in est_q]
                feats += quantile_slopes(est_q, _EST_Q_LEVELS)
        out = np.asarray(feats, dtype=np.float64)
        if out.size != self.dim:
            raise RuntimeError(f"feature dimension mismatch: {out.size} != {self.dim}")
        return out, gauss8 if self.config.gauss8_features else None

    def service_scale_seconds(
        self,
        features,
        rate: float,
        fallback: float = 1.0,
    ) -> float:
        """Observable service-time scale from the pooled history window."""
        try:
            values = np.asarray(features, dtype=float).ravel()
            index = self.names().index("log_mean_service")
            if index >= values.size:
                return float(fallback)
            mean_tokens = math.expm1(max(float(values[index]), 0.0))
            scale = mean_tokens / max(float(rate), 1e-9)
        except (ValueError, OverflowError, IndexError):
            return float(fallback)
        if not math.isfinite(scale) or scale <= 0.0:
            return float(fallback)
        return float(np.clip(scale, 1e-3, 1e4))


def apply_normalizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - mean) / std
