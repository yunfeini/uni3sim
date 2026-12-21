"""Causal feedback, stopping policy gradients and matched replay regressions."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import map_servegen_v15 as routing
import numpy as np
import pytest
import report_servegen_v15 as report
import torch
import train_servegen_v15 as train
from test_servegen_v13 import make

from src.serving.backend.vllm import _NativeVLLMControlPlane

actor = train.actor


def test_turnover_convolution_and_support():
    mix = SimpleNamespace(survival=lambda x: 2.0**-x)
    assert actor.turnover(mix, [0.0, 0.0], actor.TOKEN_S, 4) == pytest.approx(
        (3, 1, 0.75)
    )
    assert actor.turnover(mix, [1.0], 1.0, 4) == pytest.approx((3, 1, 1))
    assert actor.turnover(mix, [], 1.0, 3) == pytest.approx((4, 0, 0))


def test_prefix_replenished_before_counting_backlog():
    gate = SimpleNamespace(decode_ages=[])
    plane = object.__new__(_NativeVLLMControlPlane)
    plane.scheduler_config = SimpleNamespace(simple_cpu_offload_bytes_per_rank=None)
    plane._mtp_request_scope_validated = True
    plane.config = SimpleNamespace(max_requests=4)
    plane.scheduler = SimpleNamespace(
        controller=SimpleNamespace(phase_gate=gate, note_virtual_time=Mock()),
        waiting=[],
    )
    plane._deferred_requests = deque(SimpleNamespace(input_tokens=i) for i in range(6))
    plane._materialize_request = plane.scheduler.waiting.append
    plane.has_work = lambda: False
    plane._plan_step_once(0.1)
    assert gate.prefill_backlog == [4, 5]
    plane.scheduler.waiting.clear()
    plane._plan_step_once(0.2)
    assert gate.prefill_backlog == []


def test_dispatch_forwards_only_observed_lengths():
    worker = make(
        subset_actor={"wait": {"model": {"kind": "release_v15"}, "profile": {}}}
    )
    c = worker.controller
    g = c.phase_gate
    g.set_feedback([0.25, 0, 0], False)
    g.decode_ages = [0.001]
    g.prefill_backlog = [20]
    with patch.object(actor, "select", return_value=1):
        assert g.defer_subset(c, worker) == ["3"]
    state = g.subset_events[-1]["obs"]
    assert state["backlog"] == [20] and state["ages"] == [0.001]
    assert "output_tokens" not in state


def test_reconstruction_cannot_use_future_arrivals():
    prior = {
        "p_start": 0,
        "p_end": 0.1,
        "handoff": 0.11,
        "link_wait": 0.01,
        "transfer": 0.01,
        "d_wait": 0.07,
        "arrival": 0,
        "finish": 1,
        "x": 10,
    }
    now = dict(prior, p_start=0.5, p_end=0.6, handoff=0.6)
    queue = dict(now, p_start=0.8, p_end=0.9, handoff=0.9, x=20)
    future = dict(queue, arrival=0.7, x=30)
    b = [prior, now, now, queue, future]
    state = report.reconstruct(b, (1, 2))
    assert state == {"pressure": [0.25, 0, 0, 0], "ages": [0.3], "backlog": [20]}
    future.update(x=90, finish=100)
    prior.update(finish=2)
    assert report.reconstruct(b, (1, 2)) == state
    with pytest.raises(ValueError, match="feedback mismatch"):
        report.check(dict(state, backlog=[10, 10, 20]), b, (1, 2))


def test_attribution_and_value_components():
    base = [
        {"x": x, "y": 1, "arrival": 0, "e2e": 1.0, "finish": 1.0, "p_start": t}
        for x, t in zip([1, 3, 2, 5], [0, 1, 1, 2], strict=True)
    ]
    g = [
        dict(p, e2e=1.0 + 0.01 * i, finish=1.0 + 0.01 * i)
        for i, p in enumerate(base, 1)
    ]
    cost = report.teacher.targets(g, base, (1, 2), 1)
    assert [
        cost[k] for k in ("prior", "deferred", "admitted", "following")
    ] == pytest.approx([2.5, 5, 7.5, 10])
    r = {"gain": 0.03, "safe": False, "p99_pct": 2.0, "out_tps_pct": -2.0}
    target = train.label({"cost": cost, "effect": r})
    assert target[0] * train.prev.SCALE == pytest.approx(0.006)
    assert target[1:-1].sum() * train.prev.SCALE == pytest.approx(0.03)
    assert target[-1] == 1


def test_wait_uses_frozen_action_and_preserves_last_noop():
    item = lambda v: {"effect": {"gain": v}}
    rows = [
        {
            "client": 2,
            "events": [
                {"obs": {}, "labels": [item(0)]},
                {"obs": {}, "labels": [item(3), item(5)]},
            ],
        }
    ]
    with (
        patch.object(actor, "features", return_value=np.ones((1, 1))),
        patch.object(train.run.old.actor, "decide", return_value=(1, None)),
        patch.object(
            train, "label", side_effect=lambda x: np.full(8, x["effect"]["gain"])
        ),
    ):
        path = train.samples(rows, {"2": {}}, "full", {"frozen": True})[0][1]
    assert path[0][1][0, 0] == 3
    assert path[-1][1][0, 0] == 0


def test_exact_return_and_reach_gradient():
    p = torch.tensor(
        [[0.5, 0.5], [0.1, 0.9], [0.25, 0.75]], dtype=torch.float64, requires_grad=True
    )
    r = torch.tensor([[99.0, 2.0], [1.0, 4.0], [0.0, -1.0]])
    score = train.exact_return(p, r, [2, 1])
    assert score.item() == pytest.approx((1 + 0.5 * 0.9 * 4 - 0.75) / 2)
    score.backward()
    assert p.grad[0, 0].item() == pytest.approx(0.9 * 4 / 2)
    assert p.grad[1, 1].item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="incomplete"):
        train.exact_return(p, r, [2])


def test_capacity_and_risk_masks():
    obs = {"prompt": [10] * 4, "pressure": [0.75, 0, 0, 0], "backlog": [10, 20]}
    slots = np.zeros((4, 5))
    cfg = {
        "spill": "fit",
        "min_width": 3,
        "trigger": 0.0,
        "max_overflow": 0.25,
        "admit": 2,
    }
    assert actor.capacity(obs, slots, cfg) == 2
    slots[2, -2] = 0.3
    assert actor.capacity(obs, slots, cfg) == 1
    obs["backlog"] = [1] * 4
    assert actor.capacity(obs, slots, cfg) == 0
    obs.update(backlog=[], pressure=[0.75, 0.25, 0, 0])
    assert actor.capacity(obs, slots, cfg) == 0
    scores = np.array([[-1.0, 0.0], [2.0, 1.0], [0.1, -3.0]])
    assert actor.choose(scores, 0.0, 0.25) == 2
    assert actor.choose(scores, 0.1, 0.25) == 0


def test_map_uses_neighbors_and_defaults_to_sa():
    keys = {i: {"gamma": i} for i in range(1, 5)}
    records = [dict(client=c, **dict.fromkeys(routing.POLICIES, 0.0)) for c in keys]
    records[-1]["bounded"] = 5.0
    assert routing.route(keys, keys[1], "gamma", records)["policy"] == "SA"
    assert routing.route(keys, keys[4], "gamma", records)["policy"] == "bounded"


def test_ceiling_pools_and_respects_constraints():
    def group(v):
        p = dict.fromkeys(report.audit.STAGES, 0.0)
        return [
            dict(p, e2e=v, finish=v, x=10, y=10, arrival=0, ttft=0.2, tpot=0.01)
            for _ in range(3)
        ]

    bank = {
        "SA": ([group(1), group(1)], {}),
        "a": ([group(0.75), group(1.2)], {}),
        "b": ([group(1.3), group(0.85)], {}),
    }
    fixed, flex = report.ceiling.ceiling(bank, [0, 1])
    assert fixed == ["SA", "SA"] and flex == ["a", "b"]
    _, _, single, periods = report.ceiling.ceiling(
        bank, [0, 1], [group(0.9), group(0.9)]
    )
    assert single == ["UB", "UB"] and periods == ["a", "b"]
    _, _, _, periods = report.ceiling.ceiling(bank, [0, 1], [group(0.7), group(0.7)])
    assert periods == ["UB", "UB"]


def test_tail_weights_track_identity_swaps():
    # The slower request swaps halfway along the paired change.
    w = report.tail.weights([1, 3], [2, -2])
    np.testing.assert_allclose(w, [0.5, 0.5])
    w = report.tail.weights([1, 3], [1, 1])
    np.testing.assert_allclose(w, [0.01, 0.99])
    rng = np.random.default_rng(15)
    w = report.tail.weights(rng.random(72), rng.normal(size=72))
    assert w.sum() == pytest.approx(1.0)
