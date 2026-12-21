import numpy as np
import pytest
import torch
import train_servegen_v25 as v


@pytest.mark.parametrize("budget", [None, 8192, 6000, 1])
def test_variable_prefix_probability(budget):
    net = v.old.v23.ActorCritic().export()
    net["residual"] = [0.25, -0.2, 0.18]
    if budget is not None:
        net["budget"] = budget
    actor = v.Actor(net)
    cfg = {"model": net, "sample_seed": 12}
    x = np.zeros((7, 27))
    x[:, 0] = np.log1p(3000) / 8
    x[:, 5] = np.arange(7) / 6
    x[:4, 6] = 1
    result = v.rank.decision(x, 4, cfg, v.rank.generator(cfg))
    assert len(result["selected"]) == (
        4 if budget is None else min(4, int(np.ceil(budget / 3000)))
    )
    ids = list("abcdefg")
    e = dict(
        result,
        x=x,
        free=4,
        candidates=ids,
        dispatch=[ids[i] for i in result["selected"]],
    )
    v.rank.verify(e, cfg, v.rank.generator(cfg), prefill_budget=budget)
    lp, _, _ = v.policy(actor, e)
    assert lp.item() == pytest.approx(e["logp"], abs=1e-9)
    lp.backward()
    assert torch.isfinite(actor.residual.grad).all()
    if budget:
        with pytest.raises(ValueError, match="budget"):
            v.rank.verify(e, cfg, v.rank.generator(cfg), prefill_budget=budget + 1)


def test_pressure_updates_with_each_selection():
    x = np.zeros((2, 27))
    x[:, 0] = np.log1p([1000, 2000]) / 8
    assert v.rank.remaining_features(x, [1], 4000, 4000)[0, 2] == -0.5
    assert v.rank.remaining_features(x, [1], 4000, 3000)[0, 2] == pytest.approx(-2 / 3)


def test_dense_tokens_preserve_return():
    def make(ttft, finish):
        return [{"arrival": 0.0, "ttft": ttft, "e2e": finish, "finish": finish, "y": 5}]

    events = [
        {
            "role": "decode",
            "x": np.zeros((2, 27)),
            "candidates": ["a", "b"],
            "free": 1,
            "selected": [0],
            "t": t,
        }
        for t in [0.0, 1.0, 2.0]
    ]
    g, b = make(0.5, 3.0), make(1.5, 4.0)
    old, _ = v.old.credit(g, b, events)
    new, _ = v.credit(g, b, events)
    assert old[0, 2] == 0 and new[0, 2] == pytest.approx(4.0)
    np.testing.assert_allclose(new.sum(0), old.sum(0))
    with pytest.raises(ValueError, match="unbalanced"):
        v.credit(g, [dict(b[0], y=7)], events)


def test_dual_updates_independent():
    prices = np.array([0.2, 0.2])
    cost = v.violation({"p99_pct": 5.0, "out_tps_pct": 3.0})
    adj = v.dual_step(prices, [cost])
    assert adj[0] > prices[0] and adj[1] < prices[1]
    np.testing.assert_allclose(v.dual_step(np.zeros(2), [[0.0, 0.0]]), 0.0)


def test_defer_price_only_uses_previous_displacements():
    from defer_servegen_v25 import check

    ids = list("abcde")
    history = {}
    v.rank.update_skips(history, ids, [2, 3])
    assert history == {"a": 1, "b": 1}
    v.rank.update_skips(history, ids, [1, 2])
    assert history == {"a": 2}
    x = np.zeros((5, 28))
    x[:, 0] = np.log1p(100) / 8
    x[3, -1] = 2
    model = v.old.v23.ActorCritic().export()
    model.update(budget=8192, defer_price=0.4, residual=[0.0, 0.0, 0.0])
    model["head.weight"][0] = [0.0] * 16
    event = v.rank.decision(x, 2, {"model": model}, None)
    assert event["selected"] == [3, 0]
    e = dict(event, x=x, candidates=ids)
    check([e], {"d": 2})
    with pytest.raises(ValueError, match="history"):
        check([e], {})
