"""Regression checks for sampling, risk fitting and deterministic trace reuse."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import eval_servegen_v9 as ev
import numpy as np
import probe_servegen_v9 as probe
import reference_servegen_v9 as ref
import servegen_v9 as study
import train_servegen_v9 as train
from phase_gate import ACTOR_FEATURES
from residual_actor import RISK_FEATURES, AdmissionGuard, risk_features


def event(changed):
    a = [
        0.0,
        np.log1p(300) / 9,
        np.log1p(3) / 8,
        0.0,
        0.8,
        0.7,
        0.6,
        0.0,
        1.0,
        1.0,
        float(not changed),
    ]
    b = [0.0, 0.0, np.log1p(3) / 8, 0.0, 0.2, 0.4, 0.3, 1.0, 0.0, 0.0, float(changed)]
    return {"items": [a, b], "features": [0.0] * len(ACTOR_FEATURES)}


class V9Tests(unittest.TestCase):
    def test_stratification_and_short_episodes(self):
        for n in range(20):
            steps = [event(i % 2) for i in range(n)]
            selected = list(study.sample(steps))
            self.assertEqual(len(selected), min(n, 6))
            self.assertEqual(len({x[0] for x in selected}), len(selected))
            for i, j, rank in selected:
                self.assertTrue(j * n // 3 <= i < (j + 1) * n // 3)
                if rank == 0 and n >= 6:
                    self.assertEqual(i % 2, 1)
        self.assertEqual(
            list(study.sample([event(0), event(1), event(1)] * 3))[:2],
            [(1, 0, 0), (0, 0, 1)],
        )

    def test_probe_is_outcome_blind(self):
        steps = [event(0), event(1), event(0), event(1), event(1)]
        self.assertEqual(probe.middle(steps), 3)
        self.assertIsNone(probe.middle([event(0)]))

    def test_candidate_permutation_and_cost_direction(self):
        s = event(True)
        a = risk_features(**s, base=1)
        self.assertAlmostEqual(np.sinh(a[3]), 10.0)
        s["items"].reverse()
        np.testing.assert_allclose(a, risk_features(**s, base=1))
        b = risk_features(**s, base=0)
        np.testing.assert_allclose(b[3:6], -a[3:6])

    def test_guard_rejects_reorder_only_and_wrong_role(self):
        spec = {"role": "decode", "mode": "admission"}
        g = AdmissionGuard(spec, "decode")
        self.assertFalse(g.evaluate([1, 1, 1, 1], **event(False), base=1)[0])
        self.assertTrue(g.evaluate([1, 1, 1, 1], **event(True), base=1)[0])
        with self.assertRaises(ValueError):
            AdmissionGuard(spec, "prefill")

    def test_probability_cutoff_and_total_gain(self):
        spec = {
            "mode": "risk",
            "role": "decode",
            "limit": 0.5,
            "features": RISK_FEATURES,
            "coef": [0.0] * (len(RISK_FEATURES) + 1),
        }
        g = AdmissionGuard(spec, "decode")
        self.assertFalse(g.evaluate([1, 1, 1, 1], **event(True), base=1)[0])
        spec["coef"][0] = -2
        g = AdmissionGuard(spec, "decode")
        self.assertTrue(g.evaluate([1, -0.1, 0.2, 0], **event(True), base=1)[0])
        self.assertFalse(g.evaluate([1, -0.1, 0.1, 0], **event(True), base=1)[0])
        self.assertFalse(g.evaluate([0, 0.1, 0.1, 0], **event(True), base=1)[0])
        spec["coef"][0] = float("nan")
        with self.assertRaises(ValueError):
            AdmissionGuard(spec, "decode")

    def test_nested_fit_does_not_see_held_out_labels(self):
        x = np.random.default_rng(1).normal(size=(20, 4))
        clients = np.repeat(np.arange(5), 4)
        y = (x[:, 1] > 0).astype(float)
        p = train.diagnose(x, y, clients)
        y[:4] = 1 - y[:4]
        q = train.diagnose(x, y, clients)
        for u, v in zip(p, q, strict=True):
            np.testing.assert_allclose(u[:4], v[:4])

    def test_fresh_client_split_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "spec.json"
            p.write_text(
                json.dumps([json.loads(ref.prev.MANIFEST.read_text())["online"][0]])
            )
            with patch.object(ref, "MANIFEST", p), self.assertRaises(ValueError):
                ref.fresh(Path(d))

    def test_no_reuse_after_first_divergence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "result.json"
            p.write_text("{}")
            s = {
                **event(True),
                "x": [],
                "logp": None,
                "base_action": 1,
                "action": 1,
                "prediction": [0] * 4,
            }
            gate = {
                "mode": "residual_actor",
                "role": "colocated",
                "trajectory": [s],
                "events": 1,
            }
            model = Mock()
            model.policy.return_value = (1, 0)
            model.residual.decide.return_value = (0, None, [0] * 4)
            args = ({"colocated": model}, {"0": (0, {"result_json": str(p)})})
            with patch.object(
                ref.sim.run.phase.rr.grid,
                "policy_stats_by_pool",
                return_value={"x": {"phase_gate": gate}},
            ):
                self.assertIsNone(ev.replay(*args))
                with self.assertRaises(ValueError):
                    ev.replay(*args, own=True)
                model.residual.decide.return_value = (1, None, [0] * 4)
                self.assertEqual(len(ev.replay(*args, own=True)), 1)
                lanes = {"1": args[1]["0"], **args[1]}
                audit = ev.replay(args[0], lanes, own=True)
                self.assertEqual([row["lane"] for row in audit], ["0", "1"])
                s["logp"] = 0.0
                with self.assertRaises(ValueError):
                    ev.replay(*args)


if __name__ == "__main__":
    unittest.main()
