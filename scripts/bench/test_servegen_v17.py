"""Risk targets, admission agreement, counterfactual bounds and external inputs."""

from copy import deepcopy

import numpy as np
import pytest
import report_servegen_v17 as report
import train_servegen_v17 as train
import view_external_v16 as view
from test_servegen_v16 import coef, observation, profile

from src.serving.schedule.policy import risk_actor as actor
from src.serving.schedule.policy.phase_gate import PhaseGate
from src.serving.schedule.policy.wait_actor import decide


def test_admission_columns_preserve_v16():
    p, o = profile(), observation()
    before = deepcopy(o)
    features = actor.features(o, p, coef)
    assert features.shape == (3, 38)
    np.testing.assert_allclose(features[:, :30], actor.delay.features(o, p, coef))
    assert np.isfinite(features).all() and o == before
    assert np.all(features[0, 30:34] == 0)
    assert features[1, 36] == 1 and features[2, 36] == 2
    assert features[1, 37] > 0


def test_real_tps_stays_separate_from_wait():
    target = train.target(
        {
            "effect": {
                "gain": 0,
                "safe": False,
                "e2e_pct": 1,
                "p99_pct": 3,
                "out_tps_pct": -2,
            },
            "p_cost": {"held": 1, "following": -1},
        }
    )
    np.testing.assert_allclose(target[1:], [-0.5, -0.75, -0.5, -1, 1, 0.5, 0.25, 1])


def test_agreement_and_abstention():
    rule = {"unanimous": False, "floor": 0.35, "penalty": 1.0}
    left = 1, np.array([0.0, 0.8, 0.42])
    right = 2, np.array([0.0, 0.2, 1.0])
    assert actor.agree(left, right, rule) == (2, True)
    assert actor.agree(left, right, dict(rule, unanimous=True)) == (0, True)
    zero = 0, np.zeros(3)
    assert actor.agree(left, zero, rule) == (0, True)
    assert actor.agree(zero, zero, rule) == (0, False)
    with pytest.raises(ValueError, match="first proposal"):
        decide({"retired": True, "offered": True}, profile(), {"kind": "committee_v17"})


def test_feedback_required_for_joint_action():
    cfg = {
        "mode": "phase",
        "cross_pool": {"d_shortest": True},
        "subset_actor": {"wait": {"model": {"kind": "delay_v16"}}},
    }
    with pytest.raises(ValueError, match="subset actor"):
        PhaseGate(cfg, "prefill")
    assert (
        PhaseGate(dict(cfg, release_feedback=True), "prefill").admission
        == cfg["subset_actor"]
    )
    with pytest.raises(ValueError, match="subset actor"):
        PhaseGate(dict(cfg, release_feedback=True, hold_prefill_once=True), "prefill")


def test_sign_flip_only_when_both_contrasts_are_nonzero():
    scores = {
        k: {"reward": v}
        for k, v in zip(["pg", "pgSS", "SA", "SS"], [2.0, 1.0, 1.0, 2.0], strict=True)
    }
    assert report.interactions(scores)["interaction"] == -2
    assert report.interactions(scores)["reverse"] == 1
    scores["pgSS"]["reward"] = 2 - 1e-13
    assert not report.interactions(scores)["reverse"]


def test_external_template_includes_all_diagnostics():
    template = view.Path(view.__file__).with_suffix(".html").read_text()
    assert template.count("/*DATA*/") == 1
    for name in (*view.METRICS, *view.SOURCES):
        assert name in template
