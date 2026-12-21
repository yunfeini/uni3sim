import numpy as np
import pytest
import train_servegen_v32 as t

from src.serving.schedule.policy import neural_rank as rank


@pytest.mark.parametrize("role", t.sim.roles)
def test_set_actor(role):
    x = np.random.default_rng(11).random((9, 28))
    x[:, 0] = np.log1p(np.arange(9) * 200 + 2000) / 8
    w = {
        "q": 2,
        "k": 4,
        "rho": 1.6,
        "profile": {r: {"log_q": [2] * 6} for r in t.sim.roles},
    }
    model = {r: t.network() for r in t.sim.roles}
    cfg = t.export(model, w)[role]
    if role == "prefill":
        cfg["budget"] = 3200
    menu = t.options(x, 4, role, cfg.get("budget"))
    assert len({frozenset(a) for a in menu.values()}) == len(menu)
    assert len(menu["native"]) == (2 if role == "prefill" else 4)
    for rng in [None, np.random.default_rng(1)]:
        result = rank.decision(x, 4, {"model": cfg}, rng)
        e = dict(
            result,
            x=x,
            role=role,
            available=cfg.get("budget"),
            free=4,
            context=t.old.context(w),
        )
        assert abs(t.policy(model[role], e)[0].item() - result["logp"]) < 1e-9


def test_guard_holds_displaced_decode():
    x = np.zeros((4, 28))
    x[0, 27] = 1
    cfg = t.sim.study.head("decode", False)
    cfg["protect_skipped"] = True
    cfg["set_actor"] = {
        **{k: v.tolist() for k, v in t.network().state_dict().items()},
        "context": [0.0] * 15,
    }
    assert rank.decision(x, 1, {"model": cfg}, np.random.default_rng(3))[
        "selected"
    ] == [0]
