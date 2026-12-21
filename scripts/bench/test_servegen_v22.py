"""History causality, option locking, offline softmax gradient and branch accounting."""

from types import SimpleNamespace

import numpy as np
import pytest
import train_servegen_v22 as train

study, upper, actor = train.study, train.upper, train.fit.actor


def test_profile_excludes_current_and_unhanded():
    g = [{"x": i + 1, "y": 2 * i + 2} for i in range(12)]
    batches = [g + [{"x": 600, "y": 1}], g, []]
    profiles = list(study.histories(batches))
    assert profiles[0] == study.shared()
    expect = upper.rolling([[(r["x"], r["y"]) for r in g]], {})
    assert profiles[1] == expect
    batches[1] = [{"x": 192, "y": 500}] * 12
    assert list(study.histories(batches))[:2] == profiles[:2]


def test_history_cap_and_order():
    a = [(i, 2 * i) for i in range(1, 160)]
    history = upper.append_window([], a)
    assert len(history[0]) == 96 and history == upper.append_window(
        [], list(reversed(a))
    )
    merged = upper.append_window(history, a[:30])
    assert sum(map(len, merged)) == 96 and len(merged[0]) == 66
    assert merged[0][-1][0] > 150
    assert upper.rolling([a[:7]], {"prior": 1}) == {"prior": 1}


def test_gradient_against_exact_expectation():
    rng = np.random.default_rng(993)
    k = train.K
    z = rng.normal(size=(3, 4))
    w = rng.normal(size=(4, k))
    start = 0.8 * w
    direction = rng.normal(size=w.shape)
    q = rng.normal(size=(k, k, k))

    def joint(theta):
        p = train.softmax(z @ theta)
        return np.einsum("i,j,k->ijk", *p)

    def objective(theta):
        p = joint(theta)
        return np.sum(p * (q - train.KL * np.log(p / joint(start))))

    eps = 1e-6
    numerical = (objective(w + eps * direction) - objective(w - eps * direction)) / (
        2 * eps
    )
    assert np.sum(direction * train.grad(q, z, w, start)) == pytest.approx(
        numerical, abs=1e-8
    )


def test_matched_maps_never_use_missing_ordinal():
    items = [
        {"branches": [0, 1, 1, 0, 0], "obs": {}},
        {"branches": [0] * 5, "obs": None},
    ]
    r = {
        "items": items,
        "size": 12,
        "scores": {"utility": [0, 0.07]},
        "actions": [[0, 0], [1, 0]],
    }
    mapped = train.unpack(r)
    np.testing.assert_allclose(mapped["q"], [0, 7, 7, 0, 0])
    items[1]["branches"][3] = 2
    with pytest.raises(ValueError, match="missing"):
        train.unpack(r)


def test_route_locked_across_refresh(monkeypatch):
    model = {"kind": "hierarchy", "lower": {"kind": "guard", "min_probability": 0.6}}
    policy = actor.DecodeEvent(
        {"model": model, "profile": {}, "handoff": "renew", "limit": 3, "refresh": 1}
    )
    estimator = SimpleNamespace(
        completed=[],
        shorter_probability=lambda *_: 0.75,
        distribution=lambda *_: (np.array([1]), np.array([1.0])),
    )
    gate = SimpleNamespace(
        estimator=estimator,
        events=0,
        history=[],
        reorders=0,
        counts={"arrival": 0, "swap": 0},
    )
    ctrl = SimpleNamespace(now=1, windows_finalized=0)
    rows = [(0, "a", 0, 0, 7, 1, 10, 1), (0, "b", 0, 0, 2, 1, 9, 1)]
    sequence = iter(["veto", "UB"])
    monkeypatch.setattr(upper, "route", lambda *_: next(sequence))
    policy.feedback = dict(train.fit.snapshot([], 1), pending=1)
    policy.decide(gate, ctrl, rows, 1, [])
    policy.current.append((1, 2))
    policy.decide(gate, ctrl, rows, 1, [])
    policy.boundary(estimator)
    policy.decide(gate, ctrl, rows, 1, [])
    assert [r["obs"]["arm"] for r in gate.history] == ["veto", "veto", "UB"]
    assert [r["action"] for r in gate.history] == [0, 1, 0]
    assert [r["obs"]["history_size"] for r in gate.history] == [0, 0, 1]


def test_sixth_option_uses_rolling_weights():
    m = {
        "kind": "hierarchy",
        "lower": {"kind": "guard", "min_probability": 0.8},
        "rolling_lower": {"kind": "guard", "min_probability": 0.4},
    }
    o = {"window_profile": {}, "arm": "Roll", "confidence": 0.6}
    assert actor.select(o, {}, m)
    assert not actor.select(dict(o, arm="renew"), {}, m)
    r = train.unpack(
        {
            "items": [{"obs": {}, "branches": [0, 0, 0, 0, 0, 1]}],
            "size": 12,
            "actions": [[0], [1]],
            "scores": {"utility": [0, 0.01]},
        },
        6,
    )
    np.testing.assert_allclose(r["q"], [0, 0, 0, 0, 0, 1])


def test_pooled_tail_recomputed_for_new_option():
    def request(t):
        return {"x": 5, "y": 3, "e2e": t, "arrival": 0.0, "finish": t}

    base = [request(1) for _ in range(36)]
    outlier = [*base[:-1], request(10)]
    scores = study.targets([[base] * 5 + [outlier] for _ in range(4)])
    assert len(scores["gain"]) == 6**4
    assert scores["p99_pct"][5] == pytest.approx(0)
    assert scores["p99_pct"][-1] == pytest.approx(900)
    assert scores["breaches"][5] and scores["out_tps_pct"][5] < -1
