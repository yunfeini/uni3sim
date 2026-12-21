"""V19 distribution keys from independent ServeGen histories, plus DBS parity."""

import json
import sys

import numpy as np
import servegen_v12 as exp

sys.path[:0] = [str(exp.rr.ROOT), str(exp.rr.ROOT.parent / "DBS/src")]
from dbs.nn import features as reference

from src.serving.schedule.policy import features_np as engine
from src.serving.schedule.policy.gauss8_np import fit_gauss8

SIDECAR = exp.rr.ACTOR / "actor_sidecar.json"
Q = ("25", "50", "90", "95", "99", "999")


def encode(samples):
    cfg = json.loads(SIDECAR.read_text())["feature_config"]
    builders = [
        mod.FeatureBuilder(mod.FeatureConfig(**cfg)) for mod in (engine, reference)
    ]
    if (
        not cfg["gauss8_confidence"]
        or not cfg["estimator_quantiles"]
        or len(samples) != cfg["lookback"]
        or builders[0].names() != builders[1].names()
    ):
        raise ValueError("V19 layout drift")
    x = np.asarray(samples, dtype=float)
    if x.ndim != 2 or x.shape[1] < 1 or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("invalid completion history")
    kwargs = {
        "sample_windows": list(x),
        "arrival_counts": [x.shape[1]] * len(x),
        "now": len(x) * exp.PERIOD,
        "k": 4,
        "rate": 250.0,
        "window_sec": exp.PERIOD,
    }
    (features, mix), (dbs, expected) = [b.build_with_gauss8(**kwargs) for b in builders]
    np.testing.assert_allclose(features, dbs, rtol=1e-10, atol=1e-10)
    if features.shape != (147,) or not np.isfinite(features).all():
        raise ValueError("unexpected V19 observation")
    direct = fit_gauss8(x.ravel(), free_weights=True)
    result = {}
    for field in ("means", "variances", "weights"):
        v = getattr(mix, field)
        for model in (direct, expected):
            np.testing.assert_allclose(v, getattr(model, field), rtol=1e-10, atol=1e-10)
        result[field] = v.tolist()
    names = dict(zip(builders[0].names(), features, strict=True))
    return dict(
        **result,
        features=features.tolist(),
        log_q=[float(names["est_log_q" + q]) for q in Q],
    )


def history(meta):
    sys.path.insert(0, str(exp.sg.SERVEGEN))
    from servegen import construct

    w, _ = exp.sg.window(meta["model"], meta["client"], meta["timestamp"])
    seed = meta["seed"] + 1000000
    rng = np.random.RandomState(seed)
    # Independent, completed history. No simulated outcomes enter these keys.
    samples = construct._sample_data_batch(w, 8 * exp.N, rng)
    x, y = [
        np.array([r[f] for r in samples], float).reshape(8, exp.N)
        for f in ("input_tokens", "output_tokens")
    ]
    low, high = np.quantile((x + y) / 250.0, [0.95, 0.99])
    return {
        "seed": seed,
        "n": len(samples),
        "gamma": float(np.clip(np.log(5) / max(high - low, 1e-9), 1e-5, 10)),
        "prefill": encode(x),
        "decode": encode(y),
    }


def profiles(a, data):
    keys = {c: history(meta) for c, meta in data.items()}
    exp.cal.pin(
        a.root / "gauss8.json",
        {"sidecar": exp.sg.sha(SIDECAR), "quantiles": Q, "profiles": keys},
    )
    return keys


def descriptor(profile, kind):
    if kind == "gamma":
        return np.log([profile["gamma"]])
    roles = {"g8_y": ("decode",), "g8_xy": ("prefill", "decode")}[kind]
    return np.concatenate([profile[role]["log_q"] for role in roles])


def neighbors(teacher, query, kind, k):
    if not 1 <= k <= len(teacher):
        raise ValueError("insufficient teachers")
    return sorted(
        teacher,
        key=lambda c: (
            np.linalg.norm(descriptor(teacher[c], kind) - descriptor(query, kind)),
            c,
        ),
    )[:k]


if __name__ == "__main__":
    args = exp.options()
    profiles(args, exp.prepare(args))
