"""Causal handoff features, veto scope, risk heads and pooled ceilings."""

from types import SimpleNamespace

import numpy as np
import pytest
import report_servegen_v21 as report

fit = report.fit
actor = fit.actor


def test_observation_boundaries_and_hidden_future():
    p = {
        "arrival": 1,
        "p_end": 2,
        "handoff": 3,
        "link_wait": 0.25,
        "transfer": 0.25,
        "x": 29,
    }
    future = dict(p, arrival=4, x=222)

    def at(t):
        return fit.snapshot([p, future], t)

    assert at(1)["prompt"] == 29
    assert at(2)["pending"] == 1 and at(2)["oldest"] == 0
    assert at(2.75) == fit.snapshot([dict(p, handoff=20, y=90)], 2.75)
    assert at(3)["pending"] == 0 and at(3)["copying"] == 1
    assert at(3.5)["copying"] == 0
    single = dict(p, handoff=2, link_wait=0, transfer=0)
    assert fit.snapshot([single], 2) == fit.snapshot([], 2)


def test_rule_thresholds():
    obs = {"kv": dict(fit.snapshot([], 1), pending=3, oldest=0.019), "vetoed": False}
    assert actor.permit(obs, "cap")
    assert not actor.permit(obs, "veto") and not actor.permit(obs, "clear")
    obs["kv"]["oldest"] = 0.02
    assert not actor.permit(obs, "cap")
    obs["kv"].update(pending=4, oldest=0.001)
    assert not actor.permit(obs, "cap")
    with pytest.raises(ValueError):
        actor.DecodeEvent({"limit": 1, "probe": 0, "handoff": "renew"})


def test_first_veto_per_window_and_stale_observation():
    cfg = {
        "model": {"kind": "guard", "min_probability": 0.6},
        "profile": {},
        "handoff": "veto",
        "limit": 3,
        "refresh": 1,
    }
    state = actor.DecodeEvent(cfg)
    estimator = SimpleNamespace(
        completed=[],
        shorter_probability=lambda *_: 0.7,
        distribution=lambda *_: (np.array([2]), np.array([1.0])),
    )
    gate = SimpleNamespace(
        estimator=estimator,
        events=0,
        reorders=0,
        history=[],
        counts={"swap": 0, "arrival": 0},
    )
    ctrl = SimpleNamespace(now=1, windows_finalized=0)
    rows = [(0, "old", 0, 0, 5, 1, 10, 1), (0, "new", 0, 0, 2, 1, 9, 1)]
    state.feedback = dict(fit.snapshot([], 0), pending=1)
    with pytest.raises(ValueError, match="stale"):
        state.decide(gate, ctrl, rows, 1, [])
    state.feedback.update(now=1)
    state.decide(gate, ctrl, rows, 1, [])
    state.current.append((1, 1))
    state.decide(gate, ctrl, rows, 1, [])
    state.boundary(estimator)
    state.decide(gate, ctrl, rows, 1, [])
    assert [e["action"] for e in gate.history] == [0, 1, 0]


def test_distribution_and_positive_costs_only():
    o = {
        "kv": fit.snapshot([], 1),
        "old": [5, 6, 1, 0.01, 8],
        "new": [3, 2, 1, 0.002, 4],
        "confidence": 0.7,
        "free": 2,
        "waiting": 3,
        "running": [1, 2],
    }
    profile = {
        role: {"log_q": [0.0, 1.0, 2.0, 3.0, 4.0]} for role in ("prefill", "decode")
    }
    x = actor.features(o, profile, "distribution")
    assert len(x) == 27 and x[-2] == 3.0
    assert not np.array_equal(
        x, actor.features(dict(o, kv=dict(o["kv"], pending=1)), profile, "distribution")
    )
    m = {
        "kind": "marginal",
        "context": "distribution",
        "mu": x.tolist(),
        "sd": np.ones(27),
        "weights": [1] + [0] * 27,
        "risk_heads": [[0.8, -8, 0.4]] + [[0, 0, 0]] * 27,
        "penalty": 1.0,
        "margin": 0.0,
    }
    assert not actor.select(o, profile, m)
    assert actor.select(o, profile, dict(m, penalty=0.5))


def test_bound_pools_percentiles_and_busy_time():
    def cohort(dt):
        return [
            dict(
                dict.fromkeys(report.audit.STAGES, 0.0),
                arrival=0,
                finish=dt,
                x=7,
                y=8,
                e2e=dt,
                tpot=0.01,
                ttft=0.1,
            )
            for _ in range(36)
        ]

    bank = {m: ([cohort(2) for _ in range(4)],) for m in report.sim.MENU}
    for j in range(4):
        bank[report.sim.MENU[j + 1]][0][j] = cohort(1)
    fixed, oracle = report.bounds(bank, range(4))
    assert fixed["p99"] == 2 and oracle["p99"] == 1
    assert oracle["out_tps"] == 288 and oracle["gain"] > fixed["gain"]
