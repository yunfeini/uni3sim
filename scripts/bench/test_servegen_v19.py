"""Causality, probability gradients, and pooled order statistics."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import train_servegen_v19 as train
from test_servegen_v16 import coef, observation, profile

joint, table = train.joint, train.table


def test_event_lifetime_and_veto():
    for arm in joint.ARMS:
        cfg = {"arm": arm}
        p = joint.Coordinator(cfg, "prefill")
        d = joint.Coordinator(cfg, "decode")
        assert p.offer({}, {}, 0, 11, 110.05) == 0 and p.pending is None
        assert p.offer({}, {}, 2, 11, 110.1) == (2 if arm.startswith("P") else 0)
        assert d.order(11, 110.1) == "A"
        d.receive(p.pending)
        assert d.order(11, 110.2) == arm[-1]
        assert d.order(12, 120.0) == "A"
        with pytest.raises(ValueError, match="future"):
            d.order(11, 110.09)
        with pytest.raises(ValueError, match="duplicate"):
            p.offer({}, {}, 1, 11, 110.2)
        with pytest.raises(ValueError, match="invalid PD"):
            d.receive(p.pending)


def test_history_is_local_and_across_bursts_order_invariant():
    a = joint.Coordinator({"arm": "PS"}, "decode")
    b = joint.Coordinator({"arm": "R"}, "decode")
    x, y = SimpleNamespace(completed=[]), SimpleNamespace(completed=[])
    for j in range(12):
        a.current = [(j, 9), (j, 4)]
        b.current = a.current[::-1]
        a.boundary(x)
        b.boundary(y)
        assert x.completed == y.completed
    assert len(x.completed) == 20 and x.completed[0] == (2, 4)


def test_paired_prefix_rejects_different_backlog():
    e = {
        "window": 2,
        "index": 0,
        "t": 20.1,
        "candidates": ["a", "b"],
        "obs": {"backlog": [50]},
        "action": 1,
        "held": ["b"],
    }
    a = dict(deepcopy(e), arm="S", proposal=1, action=0, held=[])
    assert table.compare_events([e], [a], "S") == e
    a["obs"]["backlog"] = []
    with pytest.raises(ValueError, match="different pre-action"):
        table.compare_events([e], [a], "S")


def test_decode_signal_must_follow_proposal():
    events = [
        {"t": 1.0, "action": 0, "order_mode": "A"},
        {"t": 1.1, "action": 1, "order_mode": "R", "confidence": 0.599},
        {"t": 1.2, "action": 1, "order_mode": "R", "confidence": 0.6},
    ]
    assert table.verify_decode(events, {"t": 1.0}, "PR") == (2, 1, 1)
    with pytest.raises(ValueError, match="wrong signal"):
        table.verify_decode(events, {"t": 1.2}, "PR")


def test_only_cross_model_sees_pressure_and_no_future():
    o, p = dict(observation(), previous=[0.0] * 4), profile()
    alt = dict(o, pressure=[0.25, 0.5, 0.25, 1], client=999, future=123.0)
    for context in ("local", "profile", "cross"):
        x = joint.features(o, p, 1, coef, context)
        y = joint.features(alt, p, 1, coef, context)
        assert (not np.array_equal(x, y)) == (context == "cross")
        np.testing.assert_array_equal(
            x, joint.features(dict(o, level="low", reward=5.0), p, 1, coef, context)
        )


def test_exact_cohort_p99_and_tps():
    rows = []
    for i in range(6):
        options = {
            m: {"latency": list(range(1 + i, 13 + i)), "busy": 10 + i}
            for m in ("A", "PS")
        }
        if i == 0:
            options["PS"] = {"latency": [2.0] * 11 + [100.0], "busy": 8}
        rows.append({"n": int(i == 0), "arms": options})
    record = {
        "items": rows,
        "ub": {"reward": 0, "e2e": 6, "p99": 10, "out_tps": 2},
        "tokens": 144,
        "scale": 1,
    }
    scores = train.enumerate_scores(record, ("A", "PS"))
    all_y = [v for r in rows for v in r["arms"]["PS"]["latency"]]
    assert len(scores["gain"]) == 2
    assert scores["p99_pct"][1] == pytest.approx(
        100 * (np.percentile(all_y, 99) / 10 - 1)
    )
    assert scores["out_tps_pct"][1] == pytest.approx(100 * (144 / 73 / 2 - 1))


def test_joint_gradient_includes_kl_and_tail_interactions():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(3, 4))
    w = rng.normal(size=(4, 6))
    prior = w * 0.85
    q = rng.normal(size=(6, 6, 6))
    direction = rng.normal(size=w.shape)

    def objective(weights):
        p, p0 = [np.exp(z @ a) for a in (weights, prior)]
        p /= p.sum(1, keepdims=True)
        p0 /= p0.sum(1, keepdims=True)
        return np.einsum("ijk,i,j,k", q, *p) - 0.12 * (p * np.log(p / p0)).sum()

    delta = direction * 1e-6
    finite = (objective(w + delta) - objective(w - delta)) / 2e-6
    assert np.sum(train.gradient(z, w, prior, q) * direction) == pytest.approx(
        finite, abs=1e-8
    )


def test_downstream_bound_respects_prefill_and_flags_infeasible():
    from bounds_servegen_v19 import downstream

    # The fast S path must not be available after accepting the P proposal.
    arms = {
        m: {"latency": [latency] * 12, "busy": 1}
        for m, latency in zip(joint.ARMS, [5, 1, 4, 5, 3, 4], strict=True)
    }
    record = {
        "items": [{"arms": arms, "n": 1}] * 2,
        "ub": {"reward": 0, "e2e": 6, "p99": 6, "out_tps": 2},
        "tokens": 24,
        "scale": 1,
    }
    out = downstream(record, ["PA", "A"])
    assert out["choice"] == "PS S" and out["feasible"]
    assert out["delta_d"] == pytest.approx(10)
    record["ub"]["p99"] = 2
    assert not downstream(record, ["PA", "A"])["feasible"]
