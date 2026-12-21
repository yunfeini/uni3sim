"""Regression tests for V18 cross-pool action selection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import train_servegen_v18 as train
from test_servegen_v16 import profile

from src.serving.schedule.policy.controller import PolicyController
from src.serving.schedule.policy.phase_gate import PhaseGate


def request(rid, size):
    return SimpleNamespace(
        request_id=str(rid),
        prompt_token_ids=range(size),
        arrival_time=float(rid),
        num_computed_tokens=0,
    )


def test_uniboost_prefill_uses_native_updates_and_keys():
    gate = {
        "mode": "arrival",
        "cross_pool": {"d_shortest": True},
        "prefill_uniboost": True,
    }
    config = {
        "phase_gate": gate,
        "pool_role": "prefill",
        "predictor_mode": "online_causal",
    }
    native = PolicyController("uniboost", rate=250)
    joint = PolicyController("v10", config, rate=250)
    for c in (native, joint):
        for rid, length in enumerate((100, 300, 900)):
            c.note_arrival(request(rid, length))
            c.note_completion(str(rid), 1)
        c.note_virtual_time(10)
    assert native._gamma == joint._gamma != 0.1
    for i, n in enumerate((12, 360, 1300)):
        assert native.key(request(i, n)) == joint.key(request(i, n))
    with pytest.raises(ValueError, match="dedicated PD"):
        PolicyController("v10", dict(config, phase_gate=dict(gate, mode="phase")))


def test_guard_veto_is_only_for_decode(tmp_path):
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps([[100, 2], [400, 40]] * 8))
    gate = {
        "mode": "phase",
        "cross_pool": {"d_shortest": True},
        "decode_min_probability": 0.6,
        "prior": str(prior),
        "prior_sha256": train.exp.sg.sha(prior),
    }
    assert PhaseGate(gate, "prefill").min_probability == 0
    d = PhaseGate(gate, "decode")
    c = PolicyController("fcfs", k=1)
    waiting = [request(0, 400), request(1, 100)]
    d.estimator.predict = lambda prompt, attained: (prompt / 10, 1)
    for prob, changed in [(0.599, False), (0.6, True)]:
        d.estimator.shorter_probability = lambda new, old, prob=prob: prob
        d.decide(c, waiting, [])
        assert bool(d.ranks) == changed
        assert d.history[-1]["confidence"] == prob
    assert d.guarded == d.reorders == 1
    with pytest.raises(ValueError, match="decode confidence"):
        PhaseGate(dict(gate, cross_pool={"d_shortest": False}), "prefill")


def test_profile_oracle_enforces_both_loads():
    low = {"UB": {"gain": 0, "safe": True}, "pg": {"gain": 1, "safe": True}}
    high = {"UB": low["UB"], "pg": {"gain": 2, "safe": False}}
    assert train.table.choose([low], low) == "pg"
    assert train.table.choose([low, high], low) == "UB"


def test_joint_risk_and_utility():
    a = {"gain": 0.01, "safe": True, "e2e_pct": -2, "p99_pct": -3, "out_tps_pct": 2}
    b = dict(a, safe=False, p99_pct=1.25, out_tps_pct=-4)
    utility, cost, tail, loss, gain = train.targets([a, b])
    assert (cost, tail, loss, gain) == (-2, 1.25, 4, 1)
    assert utility < 0
    assert train.select(np.array([[0] * 5, [1, -2, 1.1, 0, 1]]), 1) == "UB"
    assert train.select(np.array([[0] * 5, [1, -2, 1, -1, 1]]), 1) == "SA"


def test_pg_with_partial_labels_and_ub_anchor():
    zero = {"gain": 0, "safe": True, "p99_pct": 0, "out_tps_pct": 0, "e2e_pct": 0}
    x = train.features(profile())
    labels = {"UB": [zero] * 2, "SS": [dict(zero, gain=0.02)] * 2}
    samples = {1: (x, labels), 2: (x + 1, labels)}
    initial, updated = [train.predict(train.fit(samples, n), x) for n in (0, 40)]
    assert np.all(initial[0] == 0) and np.all(updated[0] == 0)
    assert updated[2, 0] > initial[2, 0]
    np.testing.assert_array_equal(updated[:, 1:], initial[:, 1:])
    with pytest.raises(ValueError, match="coverage"):
        train.samples([], {})


def test_profile_features_ignore_future_and_identifier():
    p = profile()
    assert len(train.features(p)) == 15
    np.testing.assert_array_equal(
        train.features(p), train.features(dict(p, client=1, level="high", reward=7))
    )
    p["decode"]["log_q"][0] = np.inf
    with pytest.raises(ValueError, match="Gauss8"):
        train.features(p)
