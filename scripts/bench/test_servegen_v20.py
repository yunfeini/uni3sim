"""Membership changes, causality and the exact stopping gradient."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import train_servegen_v20 as train

actor, table = train.actor, train.table


def rows(*costs):
    return [(0, str(i), 0, 0, v, 1, 10, 1) for i, v in enumerate(costs)]


def test_exchange_must_change_admitted_set():
    assert actor.pair(rows(7, 2, 9), 2) is None
    assert actor.pair(rows(7, 2, 7), 2) is None
    assert actor.pair(rows(7, 2, 6, 3), 2) == (0, 3)
    assert actor.pair(rows(7, 7, 6, 6), 2) == (1, 2)
    assert actor.pair(rows(7, 2), 0) is None
    assert actor.pair(rows(7, 2), 2) is None


@pytest.mark.parametrize("renew", [False, True])
def test_wait_and_single_use_budget(renew):
    state = actor.DecodeEvent(
        {"probe": 1, "limit": 3, **({"refresh": 2} if renew else {})}
    )
    estimator = SimpleNamespace(
        shorter_probability=lambda *a: 0.7,
        distribution=lambda *a: (np.array([1]), np.array([1.0])),
        completed=[],
    )
    gate = SimpleNamespace(
        history=[],
        events=0,
        reorders=0,
        counts={"arrival": 0, "swap": 0},
        estimator=estimator,
    )
    controller = SimpleNamespace(windows_finalized=0, now=0.1)
    for costs in [(1, 2), (7, 2), (9, 5), (10, 2)]:
        state.decide(gate, controller, rows(*costs), 1, [])
    assert [e["action"] for e in gate.history] == [0, 1]
    assert gate.ranks == {"1": 0, "0": 1}
    state.current.append((3, 2))
    state.decide(gate, controller, rows(7, 2), 1, [])
    assert len(gate.history) == 2
    state.current.append((2, 1))
    state.decide(gate, controller, rows(7, 2), 1, [])
    assert len(gate.history) == (3 if renew else 2)
    if renew:
        assert (
            gate.history[-1]["completed"] == 2 and gate.history[-1]["obs"]["index"] == 0
        )
    state.boundary(estimator)
    assert not state.used and state.index == 0
    assert estimator.completed == [(2, 1), (3, 2)]


def test_matched_prefix_and_dispatch():
    g = {
        "events": 1,
        "reorders": 1,
        "trajectory": [
            {
                "window": 0,
                "t": 0.1,
                "action": 1,
                "candidates": ["a", "b"],
                "pair": [0, 1],
                "dispatch": ["x", "b"],
                "obs": {
                    "old": [15, 4],
                    "new": [12, 3],
                    "confidence": 0.56,
                    "index": 0,
                    "free": 1,
                    "waiting": 2,
                },
            }
        ],
    }
    cfg = {"probe": 0, "limit": 3}
    events = table.events(g, cfg)[0]
    reference = deepcopy(events)
    reference[0].update(dispatch=["x", "a"], action=0)
    assert table.verify_window(reference, events, cfg) == "first"
    reference[0]["obs"]["confidence"] = 0.6
    with pytest.raises(ValueError, match="prefix"):
        table.verify_window(reference, events, cfg)
    g["trajectory"][0]["dispatch"] = ["a"]
    with pytest.raises(ValueError, match="admission"):
        table.events(g, cfg)


def test_gradient_with_waiting_and_kl():
    rng = np.random.default_rng(8)
    xs = [rng.normal(size=(i, 4)) for i in (3, 0, 2)]
    actions = np.indices((4, 1, 3)).reshape(3, -1).T
    r = {"q": rng.normal(size=12), "actions": actions}
    w = rng.normal(size=4)
    initial = w * 0.6
    direction = rng.normal(size=4)

    def distribution(weights):
        p = np.ones(12)
        for a, x in zip(actions.T, xs, strict=True):
            if len(x):
                probs, _ = train.stop_prob(x, weights)
                p *= probs[a]
        assert p.sum() == pytest.approx(1.0)
        return p

    prior = distribution(initial)

    def score(weights):
        p = distribution(weights)
        return p @ (r["q"] - train.KL * np.log(p / prior))

    eps = 1e-6
    numerical = (score(w + eps * direction) - score(w - eps * direction)) / (2 * eps)
    assert numerical == pytest.approx(
        train.gradient(r, xs, w, initial) @ direction, abs=1e-8
    )


def test_zero_tpot_does_not_change_teacher_credit():
    scores = dict.fromkeys((*table.audit.METRICS, *table.audit.STAGES, "reward"), 1.0)
    scores["tpot"] = 0.0
    effect = table.difference(scores, scores)
    assert effect["tpot_pct"] is None and effect["gain"] == 0.0 and effect["safe"]


def test_constrained_rule_uses_wait_and_surplus():
    rule = {"kind": "constrained", "min_probability": 0.6, "surplus": 2, "risk": 1}
    obs = {
        "old": [10, 6, 0.8, 0.004, 9],
        "new": [5, 2, 0.8, 0, 4],
        "free": 1,
        "waiting": 3,
        "confidence": 0.7,
    }
    profile = {"decode": {"log_q": np.log([1, 2, 5, 7, 10, 11])}}
    assert actor.select(obs, profile, rule)
    assert not actor.select(dict(obs, waiting=2), profile, rule)
    assert not actor.select(dict(obs, old=[10, 6, 0.8, 0.05, 9]), profile, rule)
    with pytest.raises(ValueError, match="invalid"):
        actor.DecodeEvent({"probe": 0, "limit": 3, "refresh": 0})
