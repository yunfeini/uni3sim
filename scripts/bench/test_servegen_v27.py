import numpy as np
import probe_servegen_v27 as probe
import pytest
import torch
import train_servegen_v27 as train

from src.serving.schedule.policy import neural_rank


def test_interaction():
    c = train.contrasts({"AA": 0, "AS": 2, "SA": 3, "SS": 1})
    assert c["p_flip"] and c["d_flip"] and c["interaction"] == -4
    assert not train.contrasts({"AA": 0, "AS": 2, "SA": 0, "SS": 1})["p_flip"]


@pytest.mark.parametrize("role", train.study.ROLES)
def test_on_policy(role):
    actor = train.Actor(role)
    x = np.zeros((8, 28))
    x[:, 0] = np.log1p(np.arange(8) * 450 + 200) / 8
    x[:, 1] = np.linspace(1, 0, 8)
    x[:, 5] = np.arange(8) / 7
    x[:, 27] = np.arange(8) % 3
    cfg = {"model": actor.export(), "sample_seed": 55}
    rng = neural_rank.generator(cfg)
    events = [dict(neural_rank.decision(x, 4, cfg, rng), x=x) for _ in range(10)]
    assert len({tuple(e["selected"]) for e in events}) > 1
    info = train.prev.old.update_actor(
        actor,
        torch.optim.Adam(actor.parameters(), lr=0.01),
        events,
        range(10),
        train.prev.policy,
    )
    assert info["delta"] > 0 and info["entropy"] > 0
    f = train.study.rank.features
    np.testing.assert_allclose(f(x, role)[::-1], f(x[::-1], role))
    assert np.argmax(train.study.rank.scores(x, train.study.head(role, True))) == (
        0 if role == "prefill" else 7
    )


def test_probe_selection():
    ev = {"role": "decode", "candidates": range(6), "free": 2}
    assert probe.select([ev] * 10, "decode") == [4, 8]
    assert not probe.select([ev], "decode")
