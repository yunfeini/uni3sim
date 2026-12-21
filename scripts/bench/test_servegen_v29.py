import numpy as np
import pytest
import torch
import train_servegen_v29 as train

from src.serving.schedule.policy import context_rank as cr
from src.serving.schedule.policy import neural_rank as rank


def test_promotion():
    x = np.zeros((5, 28))
    x[:, 0] = np.log1p([5000, 100, 3000, 3000, 2000]) / 8
    assert rank.promote(x, [0], 1, 3000, 3) == [1, 0]
    assert rank.promote(x, [1, 2, 3], 0, 3000, 3) == [0]
    with pytest.raises(ValueError):
        rank.promote(x, [0], 0, 3000, 3)


def test_tail_wait():
    paths = [
        {
            "arrival": 1,
            "p_end": 5,
            "handoff": 6,
            "link_wait": 1,
            "transfer": 1,
            "p_wait": 2,
            "kv_wait": 1,
            "d_wait": 4,
        }
    ]
    events = [{"t": t} for t in [1, 2, 5, 6, 8, 9]]
    np.testing.assert_allclose(train.wait_tail(paths, events), [1, 2, 3, 3, 4, 7])


def test_front_and_replay():
    torch.manual_seed(3)
    x = np.random.default_rng(5).random((7, 28))
    x[:, 0] = np.log1p([1500, 3000, 2100, 3500, 500, 100, 300]) / 8
    model = train.old.ppo.old.v23.ActorCritic().export()
    model.update(residual=[0.2, 0.1, 0.01], budget=8192)
    actor = train.Actor(train.old.Actor("prefill", model).export())
    with torch.no_grad():
        actor.base[2].weight.uniform_(-0.2, 0.2)
    cfg = {"model": actor.export(), "sample_seed": 5}
    score, _ = actor.score(torch.tensor(x))
    np.testing.assert_allclose(score.detach(), cr.risk_scores(x, cfg["model"])[0])
    rng = rank.generator(cfg)
    probe = rank.generator(cfg)
    e = rank.decision(x, 3, cfg, rng)
    index = next(i for i in range(len(x)) if i not in e["selected"])
    alt = dict(cfg, model=dict(cfg["model"], control_window=2, probe_front=index))
    branch = rank.decision(x, 3, alt, probe, forced=True)
    assert branch["selected"][0] == index and rng.random() == probe.random()
    lp, _ = train.old.policy(actor, dict(e, x=x))
    assert lp.item() == pytest.approx(e["logp"])
    lp.backward()
    assert actor.base[2].weight.grad.norm() > 0


def test_gamma_boundary_replay():
    from report_long_servegen_v28 import verify_gamma

    paths = [{"input_tokens": x, "p_end": t} for x, t in [(30, 1), (50, 2), (4030, 2)]]
    # One of the simultaneous completions was registered before the tick.
    gamma = 0.08 + 0.2 * np.log(5) / (0.04 * 4000 / 250)
    rec = [{"samples": 2, "gamma_samples": 2, "gamma": gamma}]
    assert verify_gamma(paths, "prefill", rec) == 1
    with pytest.raises(AssertionError):
        verify_gamma(paths, "prefill", [dict(rec[0], gamma=3.0)])


def test_scale_interpolation():
    torch.manual_seed(19)
    x = np.random.default_rng(8).random((6, 28))
    model = train.old.ppo.old.v23.ActorCritic().export()
    model.update(residual=[0.2, 0.1, 0.01], budget=8192)
    actor = train.Actor(train.old.Actor("prefill", model).export())
    with torch.no_grad():
        actor.base[2].weight.uniform_(-0.2, 0.2)
    cfg = actor.export()
    original = cr.risk_scores(x, actor.model)[0]
    full = cr.risk_scores(x, cfg)[0]
    for scale in (0.0, 0.25, 0.5, 1.0):
        np.testing.assert_allclose(
            cr.risk_scores(x, dict(cfg, delay_scale=scale))[0],
            original + scale * (full - original),
        )
