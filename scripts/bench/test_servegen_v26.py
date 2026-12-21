"""Action replay, common random numbers, intervention and value contracts."""

import numpy as np
import pytest
import torch
import train_servegen_v26 as t
from validate_servegen_v26 import audit_history


def setup_actor():
    torch.manual_seed(18)
    model = t.prev.old.v23.ActorCritic().export()
    model.update(residual=[0.1, -0.2, 0.3], budget=8192)
    actor = t.Actor(model)
    with torch.no_grad():
        actor.attention["out"].normal_()
    x = np.random.default_rng(81).normal(size=(8, 28))
    x[:, 0] = np.log1p([3200, 3400, 3400, 1650, 1800, 2000, 400, 3600]) / 8
    x[:, -1] = np.arange(8) % 3
    return actor, x


def test_set_equivariance_and_replay():
    actor, x = setup_actor()
    scores = actor.score(torch.from_numpy(x))[0]
    base = t.rank.forward(x[:, :27], actor.export())[0]
    corr = t.rank.set_scores(x, actor.export()["attention"])
    np.testing.assert_allclose(base + corr, scores.detach().numpy(), atol=1e-10)
    np.testing.assert_allclose(
        corr[::-1], t.rank.set_scores(x[::-1], actor.export()["attention"])
    )
    cfg = {"model": actor.export(), "sample_seed": 62}
    event = dict(t.rank.decision(x, 4, cfg, t.rank.generator(cfg)), x=x)
    lp, _, _ = t.prev.policy(actor, event)
    assert lp.item() == pytest.approx(event["logp"])
    lp.backward()
    for p in actor.attention.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_action_override_and_random_alignment():
    actor, x = setup_actor()
    cfg = {"model": dict(actor.export(), control_window=2), "sample_seed": 5}
    a, b = t.rank.generator(cfg), t.rank.generator(cfg)
    t.rank.decision(x, 4, cfg, a)
    forced = t.rank.decision(x, 4, cfg, b, forced=True)
    assert forced["selected"] == [0, 1, 2] and forced["logp"] == 0.0
    assert t.rank.decision(x, 4, cfg, a) == t.rank.decision(x, 4, cfg, b)
    with pytest.raises(ValueError, match="paired"):
        t.rank.decision(x, 4, cfg, None, forced=True)


def test_pair_rejects_other_state():
    _, x = setup_actor()
    e = {
        "x": x.tolist(),
        "candidates": list("abcdefgh"),
        "free": 4,
        "selected": [2, 3, 4, 5],
        "kv": {},
        "role": "prefill",
        "t": 20.0,
        "forced": False,
    }
    f = dict(e, forced=True, selected=[0, 1, 2], t=21.0)
    row = {"client": 1, "window": 2}
    with pytest.raises(ValueError, match="pre-state"):
        t.intervention((row, [], [], [e]), (row, [], [], [f]), "prefill")
    with pytest.raises(ValueError, match="history"):
        audit_history([e])


def test_zero_contrast_and_ridge_fit():
    _, x = setup_actor()
    e = {"role": "prefill", "x": x, "free": 4}
    state = np.ones(114)
    ref = t.reference(e)
    c = t.CounterfactualCritic()
    zero = t.contrast(e, ref, state)
    f = t.contrast(e, [1, 3, 4, 5], state)
    np.testing.assert_array_equal(zero, np.zeros(28))
    assert f.shape == (28,) and np.linalg.norm(f) > 0
    target = np.arange(5.0)
    c.fit([(f, target)])
    assert np.linalg.norm(f @ c.coef - target) < np.linalg.norm(target)
    np.testing.assert_array_equal(zero @ c.coef, np.zeros(5))


def test_running_prefill_cost_is_reserved():
    from types import SimpleNamespace

    actor, _ = setup_actor()
    cfg = {
        "model": actor.export(),
        "sample_seed": 72,
        "handoff": "renew",
        "profile": {r: {"log_q": [0] * 6} for r in t.ROLES},
    }
    scheduler = t.rank.PrefillRank(cfg)
    gate = SimpleNamespace(
        history=[],
        feedback=[0.0, 0.0, 0.0, 0.0],
        events=0,
        reorders=0,
        counts={"arrival": 0, "swap": 0},
    )
    control = SimpleNamespace(
        now=1.0, windows_finalized=1, _input_tokens=lambda r: 3992
    )
    rows = [(0.3, str(i), 0, 3000) for i in range(4)]
    scheduler.decide(gate, control, rows, 3, [SimpleNamespace(num_computed_tokens=800)])
    (event,) = gate.history
    assert event["available"] == 5000 and len(event["selected"]) == 2
    ids = [str(i) for i in event["selected"]]
    event["dispatch"] = ["running", *ids]
    event["scheduled"] = {"running": 3192, ids[0]: 3000, ids[1]: 2000}
    t.rank.verify(event, cfg, t.rank.generator(cfg))
    assert t.prev.policy(actor, event)[0].item() == pytest.approx(event["logp"])
    with pytest.raises(ValueError, match="running token budget"):
        t.rank.verify(dict(event, available=8192), cfg, t.rank.generator(cfg))
