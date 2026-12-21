"""Scheduling keys for the four supported policies.

Ports of the DBS benchmark formulas (``src/dbs/policies/{v10,sjf}.py`` and
``src/dbs/policies/memguard.py``).  All keys are lower-is-better and live in
*arrival time* units so mixed workloads stay comparable.
"""

from __future__ import annotations

import math

import numpy as np

from .gauss8_np import Gauss8Mixture, fallback_gauss8

EPS = 1e-9
_DEFAULT_MIXTURE = fallback_gauss8([])


def fcfs_key(arrival: float) -> float:
    return float(arrival)


def sjf_key(pred_total: float) -> float:
    """Non-preemptive SJF on predicted response tokens."""
    return float(pred_total)


def srpt_key(pred_total: float, attained_resp: float) -> float:
    """Shortest predicted remaining processing time (response tokens)."""
    return max(float(pred_total) - float(attained_resp), 0.0)


def quantize(attained: float, bin_size: float) -> float:
    k = float(bin_size)
    w = max(float(attained), k)
    exponent = math.floor(math.log2(w / k))
    return k * (2.0**exponent)


def next_threshold(attained: float, bin_size: float) -> float:
    """Smallest geometric bin boundary strictly above ``attained``."""
    k = float(bin_size)
    w = max(float(attained), 0.0)
    if w < k - EPS:
        return k
    exponent = math.floor(math.log2(max(w, k) / k))
    threshold = k * (2.0**exponent)
    if threshold <= w + EPS:
        threshold *= 2.0
    return threshold


def v10_cap_eff(cap: float, size_hint: float, rate: float, tau: float) -> float:
    s = float(size_hint) / max(float(rate), 1e-12)
    return float(cap) * math.exp(-s / max(float(tau), 1e-12))


def v10_boost(
    mixture: Gauss8Mixture | None,
    attained_resp: float,
    size_hint: float,
    *,
    gamma: float,
    cap: float,
    tau: float,
    rate: float,
    boost_scale: float = 1.0,
) -> float:
    mix = mixture if mixture is not None else _DEFAULT_MIXTURE
    surv = mix.survival(max(float(attained_resp), 0.0))
    cdf = max(1.0 - surv, 1e-12)
    base = -math.log(cdf) / max(float(gamma), 1e-12)
    return float(boost_scale) * min(base, v10_cap_eff(cap, size_hint, rate, tau))


def v10_key(
    arrival: float,
    mixture: Gauss8Mixture | None,
    attained_resp: float,
    size_hint: float,
    *,
    gamma: float,
    cap: float,
    tau: float,
    rate: float,
    boost_scale: float = 1.0,
) -> float:
    boost = v10_boost(
        mixture, attained_resp, size_hint, gamma=gamma, cap=cap, tau=tau,
        rate=rate, boost_scale=boost_scale)
    return float(arrival) - boost


def uniboost_boost(
    prefill_tokens: float,
    *,
    gamma: float,
    rate: float,
    bin_size: float = 256.0,
    boost_scale: float = 1.0,
    max_boost: float = 1e9,
    memguard: bool = True,
) -> float:
    """DistBoost ``b_gamma`` of the known prompt/prefill length.

    Paper Eq. 3: ``phi_pre = arrival - b_gamma(s_pre)``.  The prompt length
    is known at arrival; with MemGuard it is quantized into geometric bins
    (Algorithm 1), otherwise it is scaled by ``rate`` with the minimum
    service floor from DBS BoostPolicy.
    """
    if memguard:
        w_tokens = quantize(prefill_tokens, bin_size)
    else:
        w_tokens = max(float(prefill_tokens), float(bin_size))
    w_seconds = w_tokens / max(float(rate), 1e-12)
    g = max(float(gamma), 1e-12)
    x = max(g * max(w_seconds, 0.0), 1e-12)
    value = -math.log(-math.expm1(-x)) / g
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    return float(boost_scale) * min(value, float(max_boost))


def uniboost_key(
    arrival: float,
    prefill_tokens: float,
    *,
    gamma: float,
    rate: float,
    bin_size: float = 256.0,
    boost_scale: float = 1.0,
    max_boost: float = 1e9,
    memguard: bool = True,
) -> float:
    """DistBoost prefill priority ``arrival - b_gamma(prefill_length)``."""
    return float(arrival) - uniboost_boost(
        prefill_tokens, gamma=gamma, rate=rate, bin_size=bin_size,
        boost_scale=boost_scale, max_boost=max_boost, memguard=memguard)


def uniboost_decode_key(decode_entry: float) -> float:
    """DistBoost decode priority: decode-queue entry time (pure FCFS)."""
    return fcfs_key(decode_entry)


def mixture_tokens_at(attained_resp: float, mixture: Gauss8Mixture | None,
                      rate: float) -> float:
    """Conditional remaining response tokens (diagnostics only)."""
    mix = mixture if mixture is not None else _DEFAULT_MIXTURE
    return float(mix.conditional_remaining_tokens(max(float(attained_resp), 0.0)))


def mixture_cv(mixture: Gauss8Mixture | None) -> float | None:
    """Coefficient of variation of the fitted lognormal mixture."""
    if mixture is None:
        return None
    mean = float(mixture.total_mean_tokens())
    if not math.isfinite(mean) or mean <= 0.0:
        return None
    second = float(
        np.sum(mixture.weights * np.exp(2.0 * mixture.means + 2.0 * mixture.variances))
    )
    return math.sqrt(max(second - mean * mean, 0.0)) / mean
