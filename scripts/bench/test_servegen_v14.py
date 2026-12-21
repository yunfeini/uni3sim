"""Stopping, branch targets, masks, and sampling parity for the wait policy."""

from unittest.mock import patch

import numpy as np
import pytest
import train_servegen_v14 as train
from test_servegen_v13 import make

actor = train.actor


def test_wait_preserves_budget_then_stops_until_next_burst():
    worker = make(subset_actor={"wait": {"plans": [[1, 2], [0, 1]]}})
    c = worker.controller
    g = c.phase_gate
    g.set_feedback([0, 0, 0.25], False)
    c.note_virtual_time(0.01)
    c.before_schedule(worker)
    assert not g.defer_subset(c, worker)
    g.set_feedback([0.5, 0.25, 0.25], False)
    c.note_virtual_time(0.02)
    c.before_schedule(worker)
    assert set(g.defer_subset(c, worker)) == {"2", "3"}
    assert not g.defer_subset(c, worker)
    assert g.subset_events[-1]["obs"]["previous"] == [0.0, 0.0, 0.25, 0.0]
    c.note_virtual_time(10.05)
    c.before_schedule(worker)
    assert g.defer_subset(c, worker) == ["3"]
    assert [(e["window"], e["index"]) for e in g.subset_events] == [
        (0, 0),
        (0, 1),
        (1, 0),
    ]


def test_two_candidates_and_invalid_hold():
    worker = make(subset_actor={"wait": {"plans": [[0, 1]]}})
    c = worker.controller
    g = c.phase_gate
    g.set_feedback([0, 0, 0], False)
    for r in list(worker.waiting)[2:]:
        worker.waiting.remove_request(r)
    assert g.defer_subset(c, worker) == ["1"]
    g.subset_events.clear()
    g.admission["wait"]["plans"] = [[0, 2]]
    with pytest.raises(ValueError, match="invalid deferral"):
        g.defer_subset(c, worker)


def test_backward_uses_real_wait_value_and_avoids_bad_tail():
    def outcome(gain, p99=0):
        return {
            "gain": gain,
            "safe": p99 <= 1,
            "e2e_pct": 0,
            "p99_pct": p99,
            "out_tps_pct": 0,
        }

    states = [{"prompt": [10, 30]} for _ in range(3)]
    table = {
        train.t.WAIT: outcome(0),
        (0, 1): outcome(0.01),
        (1, 1): outcome(0.02),
        (2, 1): outcome(0.03, 10),
    }
    rows = train.backward(states, table)
    assert [r["wait_target"] for r in rows] == [(1, 1), train.t.WAIT, train.t.WAIT]
    assert rows[0]["targets"][0][0] == 1.0
    assert rows[1]["targets"][0][0] == 0.0


def test_wait_floor_and_mask():
    with patch.object(actor, "predict", return_value=np.array([[-1.0], [-0.1]])):
        assert actor.decide({}, None, {"margin": 0}) == (0, None)
    with patch.object(actor, "predict", return_value=np.array([[0.2], [0.1], [0.3]])):
        assert actor.decide({}, None, {"margin": 0}) == (2, None)


def test_sampled_logp_matches_masked_torch_training():
    profile = {
        k: {
            "means": [3] * 8,
            "weights": [0.125] * 8,
            "variances": [1] * 8,
            "log_q": [2, 3, 4, 5, 6, 7],
        }
        for k in ("prefill", "decode")
    }
    obs = [
        {
            "prompt": list(range(10, 10 + n)),
            "wait": [0.005] * n,
            "pressure": [0.25, 0, 0.25, 0],
            "previous": [0] * 4,
            "index": i,
            "elapsed": 0.2,
        }
        for i, n in enumerate([2, 3, 4])
    ]
    xs = [actor.features(o, profile) for o in obs]
    model = train.init(np.vstack(xs))
    x, mask = train.batch(xs, model)
    out, lp = train.forward(x, mask, train.weights(model))
    for i, o in enumerate(obs):
        a, p = actor.decide(o, profile, model, window=3, seed=123)
        assert a < len(o["prompt"])
        assert p == pytest.approx(lp[i, a].item())
        np.testing.assert_allclose(
            out[i, : len(xs[i])].detach().numpy(),
            actor.predict(o, profile, model),
            atol=1e-10,
        )
        assert (lp[i, len(xs[i]) :].exp() == 0).all()


def test_risk_score_finite_with_constant_columns():
    import risk_servegen_v14 as risk

    x = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    model = risk.fit(x, np.array([0.0, 0.0, 1.0, 1.0]))
    probabilities = risk.predict(x, model)
    assert 0 < probabilities[0] < 0.5 < probabilities[-1] < 1
    np.testing.assert_allclose(risk.predict(x[[2, 1]], model), probabilities[[2, 1]])


def test_exhaustive_width_cases_skip_only_prior_wide_event():
    group = [{"p_start": start} for start in [0, 1, 1, 2, 2, 2, 3, 3, 3, 3]]
    assert train.t.plans(group) == [
        train.t.WAIT,
        (0, 1),
        (2, 1),
        (2, 2),
        (2, 3),
        train.t.WAIT,
    ]
