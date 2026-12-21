"""Equal-weight 8-component lognormal mixture (numpy port).

Vendored from DBS ``src/dbs/dist/gauss8.py`` (plus the A&S erf
approximation from ``src/dbs/dist/lognormal_mix.py``) so the serving
simulator can build scheduler keys without importing the training stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_COMPONENTS = 8
_TWO_PI = 2.0 * np.pi

_ERF_P = 0.3275911
_ERF_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun 7.1.26 erf approximation (abs err <= 1.5e-7)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + _ERF_P * ax)
    poly = ((((_ERF_A[4] * t + _ERF_A[3]) * t + _ERF_A[2]) * t + _ERF_A[1]) * t + _ERF_A[0]) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(np.asarray(z, dtype=float) / np.sqrt(2.0)))


def _kmeanspp(y: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centers = [float(y[rng.integers(y.size)])]
    for _ in range(1, k):
        d2 = np.min((y[:, None] - np.asarray(centers)[None, :]) ** 2, axis=1)
        total = float(d2.sum())
        probs = np.full(y.size, 1.0 / y.size) if total <= 0 else d2 / total
        centers.append(float(y[rng.choice(y.size, p=probs)]))
    return np.asarray(centers, dtype=float)


@dataclass(frozen=True)
class Gauss8Mixture:
    """Eight equal-weight lognormal components (Gaussian in log space)."""

    means: np.ndarray
    variances: np.ndarray
    weights: np.ndarray = field(
        default_factory=lambda: np.full(N_COMPONENTS, 1.0 / N_COMPONENTS)
    )

    def __post_init__(self) -> None:
        means = np.asarray(self.means, dtype=float).ravel()
        variances = np.asarray(self.variances, dtype=float).ravel()
        weights = np.asarray(self.weights, dtype=float).ravel()
        if means.size != N_COMPONENTS or variances.size != N_COMPONENTS:
            raise ValueError(
                f"Gauss8Mixture needs {N_COMPONENTS} means/variances, "
                f"got {means.size}/{variances.size}"
            )
        if weights.size != N_COMPONENTS:
            raise ValueError(f"Gauss8Mixture needs {N_COMPONENTS} weights")
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(variances)):
            raise ValueError("non-finite Gauss8 parameters")
        if np.any(variances <= 0.0):
            raise ValueError("Gauss8 variances must be positive")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or weights.sum() <= 0.0:
            raise ValueError("invalid Gauss8 weights")
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "variances", variances)
        object.__setattr__(self, "weights", weights / weights.sum())

    @property
    def sigmas(self) -> np.ndarray:
        return np.sqrt(self.variances)

    @property
    def n_components(self) -> int:
        return N_COMPONENTS

    def total_mean_tokens(self) -> float:
        return float(
            np.sum(self.weights * np.exp(self.means + 0.5 * self.variances))
        )

    def survival(self, attained_tokens: float) -> float:
        a = float(max(attained_tokens, 0.0))
        if a <= 0.0:
            return 1.0
        z = (np.log(a) - self.means) / self.sigmas
        return float(np.sum(self.weights * norm_cdf(-z)))

    def first_moment_above(self, attained_tokens: float) -> float:
        a = float(max(attained_tokens, 0.0))
        if a <= 0.0:
            return self.total_mean_tokens()
        z = (np.log(a) - self.means - self.variances) / self.sigmas
        return float(
            np.sum(
                self.weights
                * np.exp(self.means + 0.5 * self.variances)
                * norm_cdf(-z)
            )
        )

    def conditional_remaining_tokens(self, attained_tokens: float) -> float:
        """``E[S - a | S > a]`` with a stable fallback for the far tail."""
        a = float(max(attained_tokens, 0.0))
        if a <= 0.0:
            return self.total_mean_tokens()
        surv = self.survival(a)
        if surv <= 1e-9:
            return 0.0
        remaining = self.first_moment_above(a) / surv - a
        return float(max(remaining, 0.0))

    def sorted_by_mean(self) -> "Gauss8Mixture":
        """Canonical component order for observable features and checkpoints."""
        order = np.argsort(self.means)
        return Gauss8Mixture(
            means=self.means[order],
            variances=self.variances[order],
            weights=self.weights[order],
        )


def mixture_log_quantiles(
    means: np.ndarray,
    variances: np.ndarray,
    weights: np.ndarray,
    levels,
    n_iter: int = 60,
) -> np.ndarray:
    """Quantiles of the lognormal mixture, returned in log-service space."""
    m = np.asarray(means, dtype=float).ravel()
    v = np.asarray(variances, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    levels = np.asarray(levels, dtype=float).ravel()
    s = np.sqrt(v)
    lo = np.full(levels.size, float(m.min() - 10.0 * s.max()))
    hi = np.full(levels.size, float(m.max() + 10.0 * s.max()))
    for _ in range(max(8, int(n_iter))):
        mid = 0.5 * (lo + hi)
        z = (mid[None, :] - m[:, None]) / s[:, None]
        cdf = np.sum(w[:, None] * norm_cdf(z), axis=0)
        below = cdf < levels
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def fallback_gauss8(samples: np.ndarray | list[float]) -> Gauss8Mixture:
    """Deterministic fallback when the sample pool is too small for EM."""
    x = np.asarray(samples, dtype=float).ravel()
    x = x[np.isfinite(x) & (x > 0.0)]
    if x.size >= 2:
        y = np.log(x)
        mu = float(np.mean(y))
        sigma = float(max(np.std(y), 0.1))
    else:
        mu, sigma = float(np.log(500.0)), 0.6
    spread = np.linspace(-0.8, 0.8, N_COMPONENTS) * sigma
    variances = np.full(N_COMPONENTS, max(sigma * sigma, 1e-2))
    return Gauss8Mixture(means=mu + spread, variances=variances).sorted_by_mean()


def fit_gauss8(
    samples: np.ndarray | list[float],
    n_restarts: int = 1,
    max_iter: int = 80,
    tol: float = 1e-5,
    seed: int = 0,
    sigma_floor: float = 1e-2,
    free_weights: bool = False,
) -> Gauss8Mixture:
    """EM in log-service space (verbatim port of the DBS estimator)."""
    x = np.asarray(samples, dtype=float).ravel()
    x = x[np.isfinite(x) & (x > 0.0)]
    if x.size < 8:
        return fallback_gauss8(x)
    y = np.log(x)
    k = N_COMPONENTS
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(max(1, int(n_restarts))):
        centers = _kmeanspp(y, k, rng)
        mus = np.asarray(centers, dtype=float)
        var = np.full(k, max(float(np.var(y)), 1e-2))
        sigmas = np.sqrt(var)
        weights = np.full(k, 1.0 / k)
        log_w = np.full(k, -np.log(k))
        prev_ll = -np.inf
        ll = -np.inf
        for _ in range(max(1, int(max_iter))):
            z = (y[None, :] - mus[:, None]) / sigmas[:, None]
            logp = -0.5 * z * z - np.log(sigmas)[:, None] - 0.5 * np.log(_TWO_PI)
            if free_weights:
                logp = logp + log_w[:, None]
            m = np.max(logp, axis=0)
            log_norm = m + np.log(np.sum(np.exp(logp - m), axis=0))
            ll = float(log_norm.sum())
            resp = np.exp(logp - log_norm[None, :])
            nk = resp.sum(axis=1)
            live = nk > 1e-6
            if live.any():
                mus = np.where(
                    live,
                    (resp * y[None, :]).sum(axis=1) / np.maximum(nk, 1e-12),
                    mus,
                )
                new_var = np.where(
                    live,
                    (resp * (y[None, :] - mus[:, None]) ** 2).sum(axis=1)
                    / np.maximum(nk, 1e-12),
                    var,
                )
                var = np.maximum(new_var, sigma_floor * sigma_floor)
                sigmas = np.sqrt(var)
            if free_weights:
                new_w = np.maximum(nk / y.size, 1e-12)
                new_w /= new_w.sum()
                weights = new_w
                log_w = np.log(weights)
            if np.isfinite(prev_ll) and ll - prev_ll < tol:
                break
            prev_ll = ll
        if not np.isfinite(ll):
            continue
        if best is None or ll > best[0]:
            best = (ll, mus.copy(), var.copy(), weights.copy())
    if best is None:
        return fallback_gauss8(x)
    _, mus, var, weights = best
    return Gauss8Mixture(
        means=mus,
        variances=np.maximum(var, sigma_floor**2),
        weights=weights,
    ).sorted_by_mean()
