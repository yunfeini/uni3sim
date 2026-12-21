"""Offline tests for prefill mask selection and native queue restoration."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import train_servegen_v13 as train

from src.serving.schedule.policy import scheduler
from src.serving.schedule.policy import subset_actor as actor


def make(**kwargs):
    worker = scheduler._SchedulerBase()
    worker.running = []
    worker.waiting = [
        SimpleNamespace(
            request_id=str(i),
            arrival_time=0.0,
            prompt_token_ids=[1] * (i + 1),
            num_computed_tokens=0,
        )
        for i in range(4)
    ]
    return scheduler.attach_scheduling_policy(
        worker,
        "v10",
        {
            "pool_role": "prefill",
            "predictor_mode": "online_causal",
            "phase_gate": dict(
                mode="phase", cross_pool={"d_shortest": False}, **kwargs
            ),
        },
        k=4,
        window_sec=10,
    )


def test_exact_subset_restored_and_consumed_after_error():
    worker = make(hold_prefill_subset_once=[(["0", "1", "2", "3"], ["0", "3"])])
    worker.controller.phase_gate.set_feedback([0, 0, 0], False)

    def fail(self):
        assert {r.request_id for r in self.waiting} == {"1", "2"}
        raise RuntimeError("native")

    with (
        patch.object(scheduler._SchedulerBase, "schedule", fail, create=True),
        pytest.raises(RuntimeError, match="native"),
    ):
        worker.schedule()
    assert len(worker.waiting) == 4 and not worker._pd_batch_probes


@pytest.mark.parametrize("held", [[], ["0", "1"], ["2"]])
def test_invalid_plan(held):
    with pytest.raises(ValueError, match="deferral"):
        make(hold_prefill_subset_once=[(["0", "1"], held)])


def test_one_opportunity_even_when_rank_agrees():
    worker = make(subset_actor={})
    c = worker.controller
    g = c.phase_gate
    g.set_feedback([0.5, 0, 0.25], False)
    for t in [1, 2, 11]:
        c.note_virtual_time(t)
        c.before_schedule(worker)
        assert not g.defer_subset(c, worker)
    events = g.stats()["subset_events"]
    assert [e["window"] for e in events] == [0, 1]
    assert events[0]["obs"] == {
        "pressure": [0.5, 0, 0.25, 0.0],
        "prompt": [1, 2, 3, 4],
        "wait": [1.0] * 4,
    }
    assert not g.history


def test_action_count_invariance_and_guards():
    obs = {
        "prompt": [50, 100, 150, 200],
        "wait": [0.4, 0.3, 0.2, 0.1],
        "pressure": [0.0, 0.25, 0.5, 0.0],
    }
    opts = actor.actions(range(4))
    assert len(opts) == 14 and len(actor.actions(range(3))) == 6
    perm = [3, 1, 0, 2]
    rev = dict(
        obs,
        prompt=[obs["prompt"][i] for i in perm],
        wait=[obs["wait"][i] for i in perm],
    )
    a = actor.matrix(obs, None, "queue")
    b = actor.matrix(rev, None, "queue")
    for idx, held in enumerate(opts):
        np.testing.assert_allclose(
            b[idx], a[opts.index(tuple(sorted(perm[i] for i in held)))]
        )
    scores = np.zeros((14, 4))
    scores[0] = [0.04, 0, 1.1, 0]
    scores[1] = [0.03, 0, 0, -1.1]
    scores[2] = [0.02, 0, 1, -1]
    assert actor.choose(opts, scores, True, 0) == (2,)
    assert actor.choose(opts, scores, False, 0) == (0,)
    assert actor.choose(opts, scores, True, 0.02) == ()


def test_control_drift_and_wrong_plan():
    base = [
        {
            "x": 1,
            "y": 2,
            "arrival": 0.0,
            "p_start": t,
            "p_end": t + 1,
            "handoff": t + 1,
            "finish": t + 2,
        }
        for t in [0.0, 1.0, 1.0, 1.0]
    ]
    m = train.trial.event(base)
    assert m == (1, 2, 3)
    branch = [dict(p) for p in base]
    branch[2]["p_start"] += 0.2
    train.verify(base, branch, m, (2,))
    with pytest.raises(ValueError, match="wrong admission"):
        train.verify(base, branch, m, (1, 2))
    with pytest.raises(ValueError, match="control drift"):
        train.verify(base, branch, m, ())
    branch[0]["p_start"] += 0.1
    with pytest.raises(ValueError, match="prefix"):
        train.verify(base, branch, m, (2,))


def test_equal_event_weights():
    samples = [(i, np.ones((n, 3)), np.full((n, 4), i)) for i, n in enumerate((6, 14))]
    model = train.fit(samples, 1.0, "local")
    np.testing.assert_allclose(train.actor.predict(samples[0][1], model), 0.5)


def test_width_ties_preserve_earliest_arrival():
    obs = {"prompt": [300, 10, 10, 100], "wait": [0.1] * 4, "pressure": [0.0] * 4}
    assert actor.caps(obs) == [(0,), (0, 3), (0, 2, 3)]
    mixture = {
        "log_q": [2, 3, 4, 5, 6, 7],
        "means": [3] * 8,
        "variances": [1] * 8,
        "weights": [0.125] * 8,
    }
    profile = {"prefill": mixture, "decode": mixture}
    options, full = actor.candidates(obs, profile, "full")
    masks, width = actor.candidates(obs, profile, "width")
    assert masks == actor.caps(obs)
    np.testing.assert_allclose(width, full[[options.index(k) for k in masks]])
