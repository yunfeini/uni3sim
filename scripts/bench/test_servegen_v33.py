import numpy as np
import pytest
import train_servegen_v33 as t

from src.serving.schedule.policy import neural_rank as rank


@pytest.mark.parametrize("role", t.sim.roles)
def test_age_and_skip_masks(role):
    x = np.zeros((4, 28))
    x[:, 0] = [0.9, 0.8, 0.7, 0.6]
    x[:, 1] = [0.6, 0.5, 0.4, 0.3]
    e = {
        "role": role,
        "x": x,
        "free": 1,
        "available": 8192 if role == "prefill" else None,
        "context": np.zeros(15),
    }
    menu, _ = t.inputs(e)
    assert len(menu) == 3
    x[0, 3] = t.run.guard(role)["age_limit"]
    assert t.inputs(e)[0] == {"native": [0]}
    x[0, 3] = 0
    x[0, 27] = 1
    assert t.inputs(e)[0] == {"native": [0]}


@pytest.mark.parametrize("role", t.sim.roles)
def test_masked_policy_replay(role):
    w = {
        "q": 1,
        "k": 4,
        "rho": 1.6,
        "profile": {r: {"log_q": [2.0] * 6} for r in t.sim.roles},
    }
    nets = {r: t.network() for r in t.sim.roles}
    m = t.export(nets, w)[role]
    rng = np.random.default_rng(33)
    for _ in range(12):
        x = rng.random((7, 28))
        x[0, 27] = rng.integers(2)
        e = rank.decision(x, 3, {"model": m}, rng)
        menu, f = t.inputs(
            dict(
                e,
                x=x,
                free=3,
                role=role,
                context=t.old.context(w),
                available=m.get("budget"),
            )
        )
        assert list(menu.values())[e["set_index"]] == e["selected"]
        assert abs(t.logits(nets[role], f)[e["set_index"]].item() - e["logp"]) < 1e-9
