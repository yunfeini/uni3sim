"""Offline causality, held-out boundaries and reward accounting tests."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np
import run_servegen_v5 as sim
import servegen_calibration as cal
import servegen_credit as credit
import supplement_servegen_v5 as extra
import train_servegen_v5 as fit
from phase_gate import CROSS_FEATURES, LocalResidual, PhaseGate, ResidualEstimator


class ServeGenV5Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prior = [[100, 12], [1000, 160]] * 10
        cal.pin(self.root / "prior.json", self.prior)

    def test_clients_and_seeds_disjoint_including_legacy(self):
        data = cal.manifest()
        self.assertEqual(
            {k: len(v) for k, v in data.items()},
            {"prior": 24, "teacher": 6, "online": 3, "dev": 12, "validation": 15},
        )
        data["teacher"][0][1] = data["validation"][0][1]
        bad = self.root / "bad.json"
        cal.pin(bad, data)
        with patch.object(cal, "MANIFEST", bad), self.assertRaises(ValueError):
            cal.manifest()

    def test_same_trace_at_different_loads(self):
        windows = {
            "sg_fixture": {
                "pairs": self.prior,
                "times": list(range(20)),
                "simulate": True,
                "rate": 2.0,
                "mean_in": 300.0,
            }
        }
        blocks = cal.blocks(windows)
        a, b = blocks.values()
        self.assertEqual(a["rows"], b["rows"])
        self.assertAlmostEqual(b["scale"] / a["scale"], 3.0)

    def test_validation_is_not_a_training_source(self):
        with patch.object(credit, "verified", side_effect=AssertionError):
            for stage in (
                "validation",
                "interventions",
                "evaluation",
                "azure_full",
                "burstgpt3_full",
            ):
                with self.assertRaises(ValueError):
                    fit.training_rows(self.root, stage)
        with patch.object(cal, "prepare", side_effect=AssertionError):
            for stage in ("interventions", "evaluation"):
                with self.assertRaises(ValueError):
                    sim.simulate(self.root, stage, 1)

    def test_validation_detects_mutable_actor(self):
        for filename in sim.FROZEN:
            (self.root / filename).write_text("A")
        sim.lock(self.root, create=True)
        (self.root / "paired_ppo.npz").write_text("B")
        with self.assertRaises(ValueError):
            sim.lock(self.root)

    def test_distribution_mean_and_survival(self):
        base = ResidualEstimator(self.prior)
        local = LocalResidual(self.prior, 0.5, 0.25)
        self.assertEqual(base.predict(100, 1), local.predict(100, 1))
        self.assertEqual(base.predict(1000, 32), local.predict(1000, 32))
        local.observe(100, 4)
        self.assertLess(local.predict(100, 1)[0], base.predict(100, 1)[0])
        self.assertEqual(local.predict(100, 4), base.predict(100, 4))
        for a in (0, 1, 3, 4, 32, 1024):
            v, p = local.distribution(100, a)
            self.assertTrue(np.all(v > 0))
            self.assertAlmostEqual(p.sum(), 1.0)
            self.assertAlmostEqual(v @ p, local.predict(100, a)[0])
        for h, s in [(0.0, 1.0), (1.0, float("nan")), (-1.0, 2.0)]:
            with self.assertRaises(ValueError):
                LocalResidual(self.prior, h, s)

    def test_first_forecast_precedes_feedback_and_is_not_rewritten(self):
        cfg = sim.policy(
            self.root,
            "evaluation",
            sim.CO,
            "local",
            "sg_fixture",
            0,
            {"bandwidth": 0.5, "strength": 0.25},
        )
        gate = PhaseGate(cfg["phase_gate"], "colocated")
        queue = [
            Obj(request_id=str(i), arrival_time=i, n=x, num_computed_tokens=0)
            for i, x in enumerate((1000, 100))
        ]
        ctl = Obj(k=4, now=3.0, windows_finalized=0, _input_tokens=lambda r: r.n)
        gate.decide(ctl, queue, [])
        before = gate.forecasts["0"].copy()
        self.assertEqual(before["updates"], 0)
        gate.observe(1000, 100)
        gate.decide(ctl, queue, [])
        self.assertEqual(gate.forecasts["0"], before)
        self.assertNotEqual(before["prediction"], gate.estimator.predict(1000, 0)[0])

    def test_no_lookahead_in_sequential_scores(self):
        scores = list(
            cal.score(self.prior, [(100, 50)], {"bandwidth": 0.5, "strength": 0.25})
        )
        baseline = list(cal.score(self.prior, [(100, 50)], None))
        self.assertEqual(scores, baseline)
        self.assertEqual([s["attained"] for s in scores], [0, 1, 16])

    def episode(self, action, forced, cost, d):
        x = [0.0] * len(CROSS_FEATURES)
        x[CROSS_FEATURES.index("d_shortest")] = d
        event = {
            "action": action,
            "logp": None if forced else 0.0,
            "t": 0,
            "x": x,
            "pressure": [0.0] * 4,
            "order": ["b", "a"],
            "candidates": ["a", "b"],
            "dispatch": ["ab"[action]],
        }
        return {
            "signature": "trace",
            "reward": -cost + 0.1,
            "parts": {"mean": cost, "throughput": -0.1},
            "pools": {"prefill": {"trajectory": [event]}},
        }

    def test_cost_sign_both_behavior_actions(self):
        for action in (0, 1):
            a = self.episode(action, False, 2 - action, 0)
            b = self.episode(1 - action, True, 1 + action, 0)
            row = credit.contribution(a, b, 0, "prefill")
            self.assertAlmostEqual(row["delta_shortest"], 1.0)
            self.assertEqual(row["components"], {"mean": 1.0, "throughput": 0.0})
            a["reward"] += 0.1
            with self.assertRaises(ValueError):
                credit.contribution(a, b, 0, "prefill")

    def test_supplement_excludes_original_indices_and_unreachable_branches(self):
        ctx = ("sg_fixture", sim.PD, 1, "low")
        runs = {}
        for d, n in enumerate((2, 5)):
            runs[f"d{d}_-1"] = {"pools": {"prefill": {"trajectory": [{}] * n}}}
            for i in (1, 3):
                runs[f"d{d}_{i}"] = {}
        with patch.object(cal, "selection", return_value={"kernel": None}):
            plan = extra.plan(self.root, {ctx: runs})
        self.assertEqual({k[-1] for k in plan}, {"d0_0", "d1_0", "d1_2", "d1_4"})
        for key, config in plan.items():
            d, i = key[-1].split("_")
            cross = config["phase_gate"]["cross_pool"]
            self.assertEqual(cross, {"d_shortest": d == "d1", "flip": int(i)})

    def test_interaction_uses_matched_states_only(self):
        rows = []
        for d in (0, 1):
            effect = credit.contribution(
                self.episode(0, False, 2, d),
                self.episode(1, True, 3 - 2 * d, d),
                0,
                "prefill",
            )
            rows.append(
                {
                    "dataset": "sg_example",
                    "role": "prefill",
                    "d": d,
                    "load": "low",
                    **effect,
                }
            )
        c, a, b = next(credit.contrasts(rows))
        self.assertTrue(c["reversal"])
        self.assertAlmostEqual(c["interaction"], 2.0)
        self.assertAlmostEqual(c["mean"], 2.0)
        self.assertEqual(len(list(credit.contrasts([a]))), 0)
        b["state"]["pressure"][1] = 0.4
        self.assertFalse(list(credit.contrasts(rows)))


if __name__ == "__main__":
    unittest.main()
