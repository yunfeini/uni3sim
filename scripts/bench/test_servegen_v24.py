import numpy as np
import torch
import train_servegen_v24 as train


def path(finish):
    return {"arrival": 0.0, "finish": finish, "e2e": finish, "ttft": finish / 2}


def test_cross_pool_credit():
    g, b = [path(1), path(3)], [path(2), path(2)]
    events = [
        {
            "t": t,
            "role": r,
            "candidates": ["a", "b"],
            "free": 1,
            "selected": [1],
            "x": np.ones((2, 27)),
        }
        for t, r in zip([0, 0.9, 1.5], ["prefill", "decode", "prefill"], strict=True)
    ]
    rewards, states = train.credit(g, b, events)
    np.testing.assert_allclose(rewards.sum(0), [0, -49, -100 / 3, 0, -50], atol=1e-9)
    assert rewards[1, 0] > 0 and rewards[1, 4] == 0
    assert states.shape == (3, 114)
    _, other = train.credit(b, g, events)
    np.testing.assert_array_equal(states, other)
    values = np.ones_like(rewards)
    adv = train.targets(rewards, values, lam=1)
    np.testing.assert_allclose(adv + values, rewards[::-1].cumsum(0)[::-1], atol=1e-9)
    np.testing.assert_allclose(adv[-1], rewards[-1] - values[-1])


def test_critic_gradients():
    critic = train.Critic()
    out = critic(torch.ones((3, 114), dtype=torch.float64))
    assert out.shape == (3, 5)
    out.sum().backward()
    for head in critic.heads.values():
        assert head.weight.grad.norm() > 0


def test_role_seeds():
    rank = train.v23.rank
    cfg = {
        "model": {"kind": "dual_rank", "prefill": {}, "decode": {}},
        "sample_seed": 4,
    }
    assert [rank.role_config(cfg, r)["sample_seed"] for r in train.sim.ROLES] == [
        1000004,
        4,
    ]


def test_prefix_admission_before_native_queue_limit():
    from collections import deque
    from types import SimpleNamespace

    rank = train.v23.rank
    model = train.v23.ActorCritic().export()
    cfg = {
        "model": model,
        "handoff": "renew",
        "sample_seed": 24,
        "profile": {role: {"log_q": [1] * 6} for role in train.sim.ROLES},
    }
    actor = rank.PrefillRank(cfg)
    gate = SimpleNamespace(
        history=[],
        feedback=[0.0, 1.0, 0.0, 0.0],
        opportunities=0,
        counts={"swap": 0, "arrival": 0},
        events=0,
        reorders=0,
    )
    ctrl = SimpleNamespace(now=1.0, windows_finalized=0)
    queue = deque(
        SimpleNamespace(request_id=str(i), input_tokens=i + 1, arrival_time_s=0.5)
        for i in range(8)
    )
    actor.select_prefix(gate, ctrl, queue, 8)
    assert not gate.history
    actor.select_prefix(gate, ctrl, queue, 4)
    (event,) = gate.history
    ids = [r.request_id for r in queue]
    assert len(set(ids)) == 8
    rank.verify(dict(event, dispatch=ids[:4]), cfg, rank.generator(cfg))
    assert ids[4:] == [str(i) for i in range(8) if str(i) not in ids[:4]]


def test_chunked_prefill_dispatch():
    import pytest

    rank = train.v23.rank
    cfg = {"model": train.v23.ActorCritic().export()}
    cfg["model"]["head.weight"][0] = [0.0] * 16
    x = np.zeros((5, 27))
    x[:, 0] = np.log1p(3000) / 8
    e = {
        "candidates": list("abcde"),
        "x": x,
        "free": 4,
        "dispatch": list("abc"),
        **rank.decision(x, 4, cfg, None),
    }
    rank.verify(e, cfg, None, prefill_budget=8192)
    with pytest.raises(ValueError, match="dispatch"):
        rank.verify(e, cfg, None)
    for ids in ["ab", "acb", "abcd"]:
        with pytest.raises(ValueError, match="dispatch"):
            rank.verify(dict(e, dispatch=list(ids)), cfg, None, prefill_budget=8192)
