"""Queue forecast, teacher separation and exact binary feedback tests."""

from unittest.mock import patch

import numpy as np
import pytest
import report_servegen_v16 as report
import torch
import train_servegen_v16 as train
from test_servegen_v13 import make

actor = train.actor
coef = [1.0, 1.0, 0.0, 0.0]


def profile():
    return {
        k: {
            "means": [3.0] * 8,
            "variances": [1.0] * 8,
            "weights": [0.125] * 8,
            "log_q": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
        for k in ("prefill", "decode")
    }


def observation():
    return {
        "ages": [0.01],
        "pressure": [0.25, 0.0, 0.25, 0],
        "prompt": [1, 3, 2],
        "wait": [0.002, 0.001, 0],
        "backlog": [5, 6, 7, 8],
        "elapsed": 0.2,
        "index": 2,
    }


def test_requeue_before_suffix_and_spill():
    o = observation()
    t, e = actor.schedule(o["prompt"], o["backlog"], (1,), coef)
    assert t.tolist() == [0, 4, 0, 4, 4, 4, 26]
    assert e.tolist() == [4, 26, 4, 26, 26, 26, 35]
    t, e = actor.schedule(o["prompt"], [], (), coef)
    assert np.all(t == 0) and np.all(e == 7)
    assert actor.duration([], coef) == 0


def test_fold_excludes_timing_labels():
    rows = [
        {"client": 1, "tokens": [i], "ms": sum(actor.basis([i]))}
        for i in (10, 60, 140, 250, 300, 500)
    ]
    rows.append({"client": 2, "tokens": [10], "ms": 1e6})
    np.testing.assert_allclose(train.fit_time(rows, 2), [1.0] * 4, atol=1e-8)


def test_wait_estimate_uses_only_visible_requests():
    o = observation()
    x = actor.features(o, profile(), coef)
    assert x.shape == (3, 30)
    assert np.all(x[0, :11] == 0)
    assert x[1, 3] == pytest.approx(4 / 12)
    assert x[1, 4] == pytest.approx((-3 * 3 + 19) / 12)
    assert x[1, 11] == 4 and x[1, 14] == 1
    np.testing.assert_allclose(
        actor.features(dict(o, actual_y=[500], future=[9]), profile(), coef), x
    )
    with pytest.raises(ValueError):
        actor.features(dict(o, ages=[]), profile(), coef)


def test_dispatch_routes_to_delay_actor():
    worker = make(
        subset_actor={"wait": {"model": {"kind": "delay_v16"}, "profile": {}}}
    )
    c = worker.controller
    g = c.phase_gate
    g.set_feedback([0.25, 0, 0], False)
    g.decode_ages = [0.02]
    g.prefill_backlog = [21]
    with patch.object(actor, "select", return_value=2):
        assert set(g.defer_subset(c, worker)) == {"2", "3"}
        assert not g.defer_subset(c, worker)
    assert g.subset_events[-1]["obs"]["backlog"] == [21]


def test_online_policy_matches_tree_and_wait_floor():
    o = observation()
    model = {"stage": "delay", "coef": coef, "tail": 0.0, "wait": 0.5, "margin": 0.0}
    x = actor.features(o, profile(), coef)
    n = actor.select(o, profile(), model)
    reward = train.execute([(x, None, [train.pg.ZERO, "a", "b"])], model)
    assert reward == [train.pg.ZERO, "a", "b"][n]
    with patch.object(actor, "scores", return_value=np.array([-3.0, -1.0, -2.0])):
        assert actor.select(o, profile(), model) == 0


def test_proposal_order_and_rejection():
    model = {"stage": "delay", "tail": 0.0, "wait": 0.0}
    x = np.zeros((3, 30))
    x[:, 17] = 1
    x[1, 0], x[1, 2], x[2, 0] = -1.0, 1.0, -2.0
    offers = [(0, [("a", 1, x)]), (1, [("b", 2, x)])]
    assert report.select_offer(offers, model, False) == "a"
    assert report.select_offer(offers, model, True) == "b"
    x[1, 0] = 1.0
    assert report.binary.decide(offers, model) == "SA"
    assert report.binary.decide([], model) == "SA"
    with pytest.raises(ValueError):
        report.select_offer([(0, [("a", 1, x), ("b", 2, x + 1)])], model, False)


def test_gate_gradient_uses_realized_vs_zero():
    z = torch.tensor([0.0, 0.0], requires_grad=True)
    gain, kl = report.binary.binary_objective(z, z.detach(), torch.tensor([2.0, -1.0]))
    assert gain.item() == pytest.approx(0.25) and kl.item() == pytest.approx(0.0)
    gain.backward()
    np.testing.assert_allclose(z.grad.numpy(), [0.25, -0.125])


def test_gated_rejection_expires_only_at_next_window():
    w = make(
        subset_actor={
            "wait": {"model": {"kind": "gated_v16", "coef": coef}, "profile": profile()}
        }
    )
    c = w.controller
    gate = c.phase_gate
    gate.set_feedback([0, 0, 0], False)
    gate.decode_ages = []
    gate.prefill_backlog = []
    with (
        patch.object(report.old.actor, "offers", return_value=[2]),
        patch.object(
            actor,
            "scores",
            side_effect=[np.array([0, 0, -1, 0]), np.array([0, 0, 1, 0])],
        ),
    ):
        c.note_virtual_time(0.05)
        c.before_schedule(w)
        assert not gate.defer_subset(c, w)
        assert not gate.defer_subset(c, w)
        assert gate.subset_events[-1]["obs"]["retired"]
        c.note_virtual_time(10.1)
        c.before_schedule(w)
        assert set(gate.defer_subset(c, w)) == {"2", "3"}


def test_order_average_splits_interacting_tail_changes():
    import verify_servegen_v16 as verify

    def group(v):
        p = dict.fromkeys(report.audit.STAGES, 0.0)
        return [
            dict(p, e2e=v, finish=v, x=10, y=10, arrival=0, ttft=0.2, tpot=0.01)
            for _ in range(3)
        ]

    before = [group(1), group(1)]
    after = [group(2), group(2)]
    contributions = verify.attribute(before, after, [0, 1], [0, 1])
    assert [v["p99"] for v in contributions] == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError):
        verify.attribute(before, after, [0, 1], [0])
