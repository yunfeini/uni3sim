"""Native inference parity, on-policy gradients and split contracts."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import train_servegen_v23 as train

rank = train.rank


def network():
    torch.manual_seed(32)
    return train.ActorCritic()


def test_ordered_probabilities():
    x = np.random.default_rng(1).normal(size=(4, rank.DIM))
    actor = network()
    logits, value = rank.forward(x, actor.export())
    mass = 0
    for selected in itertools.permutations(range(4), 2):
        lp, _, v = train.policy(actor, {"x": x.tolist(), "selected": selected})
        weights = np.exp(logits)
        i, j = selected
        expected = (
            weights[i] / weights.sum() * weights[j] / (weights.sum() - weights[i])
        )
        assert float(lp.detach().exp()) == pytest.approx(expected)
        assert float(v.detach()) == pytest.approx(value)
        mass += expected
    assert mass == pytest.approx(1)
    assert rank.sample(logits, 2)[0] == np.argsort(-logits)[:2].tolist()


def test_sample_replay_and_dispatch():
    cfg = {"model": network().export(), "sample_seed": 7}
    rng = rank.generator(cfg)
    x = np.random.default_rng(31).normal(size=(4, rank.DIM)).tolist()
    events = []
    for _ in range(6):
        e = dict(candidates=list("abcd"), x=x, free=2, **rank.decision(x, 2, cfg, rng))
        e["dispatch"] = ["run", *[e["candidates"][i] for i in e["selected"]]]
        events.append(e)
    assert len({tuple(e["selected"]) for e in events}) > 1
    rng = rank.generator(cfg)
    for e in events:
        rank.verify(e, cfg, rng)
    with pytest.raises(ValueError, match="dispatch"):
        rank.verify(dict(events[0], dispatch=[]), cfg, rank.generator(cfg))
    with pytest.raises(ValueError, match="replay"):
        rank.verify(dict(events[0], logp=8.0), cfg, rank.generator(cfg))


def test_no_shorter_filter_or_ordinal_cap():
    cfg = {"model": network().export(), "handoff": "renew", "profile": {}}
    d = rank.NeuralRank(cfg)
    d.profile = {side: {"log_q": [3.0] * 6} for side in ("prefill", "decode")}
    d.feedback = {
        "now": 1.0,
        "pending": 1,
        "oldest": 0.1,
        "copying": 0,
        "prefill": 0,
        "prompt": 0,
    }
    estimator = SimpleNamespace(
        distribution=lambda *a: (np.array([1]), np.array([1.0]))
    )
    gate = SimpleNamespace(
        history=[],
        counts={"swap": 0, "arrival": 0},
        events=0,
        reorders=0,
        estimator=estimator,
    )
    rows = [(0.0, str(i), 0.0, 0.0, 3.0, 0.7, 100, 1) for i in range(4)]
    control = SimpleNamespace(now=1.0, windows_finalized=2)
    d.decide(gate, control, rows, 4, [])
    assert not gate.history
    for _ in range(6):
        d.decide(gate, control, rows, 1, [])
    assert gate.events == 6 and len(gate.ranks) == 4
    d.feedback["now"] = 0.0
    with pytest.raises(ValueError, match="stale"):
        d.decide(gate, control, rows, 1, [])


def test_gae_bootstraps_only_within_episode():
    events = [{"value": 0.4}, {"value": -0.2}]
    np.testing.assert_allclose(train.gae(events, 1, 1), [[0.6, 1.0], [1.2, 1.0]])
    np.testing.assert_allclose(train.gae(events, 1, 0), [[-0.6, -0.2], [1.2, 1.0]])
    assert train.gae([], 1) == []
    assert train.utility({"gain": 0.02, "p99_pct": 1, "out_tps_pct": -1}) == 0.02
    assert train.utility(
        {"gain": 0.02, "p99_pct": 2, "out_tps_pct": -3}
    ) == pytest.approx(-0.006)


def test_on_policy_update_rejects_stale_rollout():
    actor = network()
    cfg = {"model": actor.export()}
    opt = torch.optim.Adam(actor.parameters(), lr=0.002)
    rng = np.random.default_rng(0)
    demos = []
    for i in range(6):
        x = rng.normal(size=(4, rank.DIM)).tolist()
        e = dict(x=x, **rank.decision(x, 1, cfg, rng))
        demos.append(({"gain": 0.01 * (-1) ** i, "p99_pct": 0, "out_tps_pct": 0}, [e]))
    before = actor.head.weight.detach().clone()
    stats = train.update(actor, opt, demos, None, 0.0)
    assert stats["weight_delta"] > 0 and not torch.equal(
        before[0], actor.head.weight[0]
    )
    with pytest.raises(AssertionError):
        train.update(actor, opt, demos, None, 0.0)


def test_client_split():
    assert set(train.sim.VALID).isdisjoint(set().union(*train.sim.TRAIN))
