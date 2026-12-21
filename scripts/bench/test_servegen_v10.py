"""Joint risk, optimization, and external pairing regression checks."""

import unittest
from unittest.mock import Mock, patch

import external_servegen_v10 as ext
import numpy as np
import report_servegen_v10 as report
import torch
import train_servegen_v10 as train
from residual_actor import (
    JOINT_FEATURES,
    MARGIN,
    RISK_COSTS,
    JointGuard,
    joint_features,
)
from scipy.special import softmax
from test_servegen_v9 import event


def spec(role="decode"):
    return {
        "mode": "joint",
        "role": role,
        "features": JOINT_FEATURES,
        "coef": np.zeros((8, len(JOINT_FEATURES) + 1)),
        "dual": [0.0, 0.0, 0.0, 0.0],
    }


class V10Tests(unittest.TestCase):
    def test_units_and_direction(self):
        gains = np.array([-0.003, -0.002, -0.005])
        np.testing.assert_allclose(train.harm(gains, 2), [2, 8, 10])
        np.testing.assert_allclose(train.harm(-gains, 2), [-2, -8, -10])

    def test_multi_harm_is_not_product_of_marginals(self):
        self.assertEqual(RISK_COSTS[5].tolist(), [1, 0, 1, 1])
        self.assertEqual(RISK_COSTS[2].tolist(), [0, 1, 0, 0])
        s = spec()
        s["coef"][:, 0] = -1000
        s["coef"][[0, 7], 0] = 1000
        selected, d = JointGuard(s, "decode").evaluate(
            [1, 0.3, 0.1, 0.1], **event(True), base=1
        )
        self.assertTrue(selected)
        np.testing.assert_allclose(d["risk_costs"], [0.5] * 4)
        self.assertAlmostEqual(sum(d["joint_probabilities"]), 1.0)

    def test_dual_penalty_changes_decision(self):
        s = spec()
        s["dual"] = [0, 0, 0, 2]
        pick, d = JointGuard(s, "decode").evaluate(
            [1, 0.3, 0.1, 0.1], **event(True), base=1
        )
        self.assertFalse(pick)
        self.assertLess(d["adjusted_logit"], 0)
        self.assertFalse(
            JointGuard(spec(), "decode").evaluate([2, 0, 0, 0], **event(True), base=1)[
                0
            ]
        )

    def test_role_support_and_model_checks(self):
        for role in train.prev.ROLES:
            s = spec(role)
            pick, _ = JointGuard(s, role).evaluate([2, 1, 1, 0], **event(False), base=1)
            self.assertEqual(pick, role == "prefill")
        with self.assertRaises(ValueError):
            JointGuard(spec(), "colocated")
        for k, v in (
            ("dual", [-1, 0, 0, 0]),
            ("coef", np.zeros((7, 15))),
            ("features", []),
        ):
            with self.assertRaises(ValueError):
                JointGuard({**spec(), k: v}, "decode")

    def test_dual_feasibility(self):
        x = torch.zeros(10, dtype=torch.float64)
        p = torch.ones((10, 4), dtype=torch.float64) * 0.4
        target = x.new_tensor([0.12, 0.3, 0.3, 0.3])
        dual = train.enforce_budget(x, p, p, target, x.new_zeros(4))
        self.assertGreater(float(dual[0]), 0.0)
        self.assertEqual(float(dual[1:].sum()), 0.0)
        self.assertLessEqual(
            float(((x - p @ dual).sigmoid()[:, None] * p).mean(0)[0]), 0.120001
        )

    def test_crossfit_ignores_both_loads_of_client(self):
        x = np.random.default_rng(5).normal(size=(32, 5))
        y = np.arange(32) % 8
        clients = np.repeat(np.arange(4), 8)
        a = train.crossfit(x, y, clients)
        y[:8] = 0
        b = train.crossfit(x, y, clients)
        for p, q in zip(a, b, strict=True):
            np.testing.assert_allclose(p[:8], q[:8])
            np.testing.assert_allclose(p.sum(1), 1.0)

    def test_runtime_matches_training_for_all_roles(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(48, len(JOINT_FEATURES)))
        coef = train.fit_softmax(x, np.arange(48) % 8)
        for role in train.prev.ROLES:
            s = spec(role)
            s["coef"] = coef
            s["dual"] = [0.4, 0.5, 0.7, 0.9]
            for base in (0, 1):
                step = event(True)
                state = joint_features(**step, base=base)
                probabilities = softmax(coef @ np.r_[1, state])
                score = 1.8 - MARGIN - probabilities @ RISK_COSTS @ s["dual"]
                pick, info = JointGuard(s, role).evaluate(
                    [1.8, -0.1, 0.2, 0.3], **step, base=base
                )
                np.testing.assert_allclose(info["joint_probabilities"], probabilities)
                self.assertAlmostEqual(info["adjusted_logit"], score)
                self.assertEqual(pick, score > 0)

    def test_penalty_veto_is_distinct_from_weight_change(self):
        state = {
            **event(True),
            "action": 0,
            "base_action": 0,
            "admission_change": True,
            "prediction": [0.9, -0.2, 0.3, 0.4],
        }
        phase = {
            "role": "decode",
            "trajectory": [state, {**state, "prediction": [0.2, 0.1, 0.1, 0.3]}],
        }
        gate = Mock()
        gate.residual.decide.return_value = (1, None, [])
        with (
            patch.object(report.Path, "read_text", return_value="{}"),
            patch.object(
                ext.phase.rr.grid,
                "policy_stats_by_pool",
                return_value={"d": {"phase_gate": phase}},
            ),
        ):
            counts = report.decision_counts(
                {"0": (0, {"result_json": "native"})}, {"decode": gate}
            )["decode"]
            self.assertEqual(counts["penalty_veto"], 1)
            self.assertEqual(counts["weight_disagreement"], 1)
            self.assertEqual(counts["plain_only"], 2)

    def test_external_freeze_and_slice(self):
        with (
            patch.object(train, "lock", side_effect=ValueError("freeze first")),
            patch.object(ext.phase.rr.grid, "_load_full_trace") as read,
        ):
            with self.assertRaisesRegex(ValueError, "freeze first"):
                ext.external(None, 1000)
            read.assert_not_called()
        with patch.object(train, "lock"), self.assertRaisesRegex(ValueError, "slice"):
            ext.external(None, 999)
        self.assertEqual(len(ext.contexts(1000)), 24)

    def test_windows_cannot_overwrite_or_cross_pair(self):
        rows = [
            {
                "dataset": "azure_full",
                "scenario": "pd_disagg",
                "start": offset,
                "queues": 1,
                "load": "low",
                "policy": m,
                "reward": int(m == "joint"),
                **dict.fromkeys((*report.METRICS, report.TPS), 1.0),
            }
            for offset in train.STARTS
            for m in ("risk", "joint")
        ]
        methods = ("risk", "joint")
        effects = report.summarize(rows, methods)
        self.assertEqual(max(r["wins"] for r in effects), 2)
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                report.summarize(bad, methods)

    def test_episode_losses_use_physical_thresholds(self):
        ref = dict.fromkeys((*report.METRICS, "reward", report.TPS), 100.0)
        a = {**ref, "e2e_mean_s": 100.002, "e2e_p99_s": 100.004, report.TPS: 94}
        b = {**ref, "e2e_p99_s": 100.006, report.TPS: 95}
        d = report.effect([(a, ref), (b, ref), (ref, ref)])
        self.assertEqual(d["mean_harms"], 1)
        self.assertEqual(d["tail_harms"], 1)
        self.assertEqual(d["throughput_harms"], 1)
        self.assertEqual(d["multiple_harms"], 1)
        self.assertEqual(d["any_harm"], 2)


if __name__ == "__main__":
    unittest.main()
