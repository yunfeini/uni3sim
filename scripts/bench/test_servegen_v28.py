from copy import deepcopy

import numpy as np
import pytest
import torch
import train_servegen_v28 as train

rank = train.ppo.rank


@pytest.mark.parametrize("role", train.study.roles)
def test_risk_prefix_and_kl(role):
    torch.manual_seed(3)
    base = train.ppo.old.v23.ActorCritic().export()
    base.update(residual=[0.2, 0.1, 0.01])
    if role == "prefill":
        base["budget"] = 8192
    actor = train.Actor(role, base)
    actor.risk.requires_grad_(False)
    x = np.random.default_rng(4).random((8, 28))
    x[:, 0] = np.log1p(np.arange(8) * 200 + 2200) / 8
    x[:, 5] = np.arange(8) / 7
    cfg = {"model": actor.export(), "sample_seed": 45}
    rng = rank.generator(cfg)
    events = [dict(rank.decision(x, 4, cfg, rng), x=x) for _ in range(8)]
    if role == "prefill":
        assert min(len(e["selected"]) for e in events) < 4
    lp, seq = train.batch(actor, events)
    np.testing.assert_allclose(
        lp.detach().numpy(), [e["logp"] for e in events], atol=1e-10
    )
    assert train.divergence(seq, seq, len(events)).item() == 0
    anchor = deepcopy(actor)
    opt = torch.optim.Adam(actor.base.parameters(), lr=0.001)
    info = train.update(actor, anchor, opt, events, range(8), 12.0)
    assert info["anchor_kl"] > 0 and info["delta"] > 0
    assert actor.export()["risk"] == anchor.export()["risk"]


def test_teacher_override_guard():
    x = np.zeros((4, 28))
    model = train.sim.head("decode", True)
    model["control_window"] = 2
    with pytest.raises(ValueError):
        rank.decision(x, 1, {"model": model}, None, forced=True)
    model["teacher_probe"] = True
    assert rank.decision(x, 1, {"model": model}, None, forced=True)["selected"] == [0]


def test_signed_teacher_targets():
    np.testing.assert_array_equal(
        train.study.gain({"e2e_pct": -1.0, "p99_pct": 3.0, "out_tps_pct": 2.0}),
        [1.0, -3.0, 2.0],
    )
