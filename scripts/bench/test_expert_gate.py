"""Offline tests for the gate, its PPO update and replica measurement."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/bench"))
import run_replica_grid as rr
import compare_replicas as report
import train_expert_gate as train

# Avoid importing the full simulator in a training environment.
package = types.ModuleType("_gate_test")
package.__path__ = [str(ROOT / "src/serving/schedule/policy")]
sys.modules[package.__name__] = package
from _gate_test.controller import PolicyController
from _gate_test.actor_runtime import OnlineSizePredictor
from _gate_test.expert_gate import ACTIONS, ExpertGate


class ReplicaTest(unittest.TestCase):
    def test_split_excludes_teacher_and_preserves_order(self):
        rows, factor = rr.split_rows(list(range(11)), 0, 8, teacher_count=3)
        self.assertEqual(rows, [1, 2, 3, 4, 6, 7, 8, 9])
        self.assertEqual(rows[1::2], [2, 4, 7, 9])
        self.assertAlmostEqual(factor, 11 / 8)
        with self.assertRaises(ValueError):
            rr.split_rows(list(range(11)), 1, 8, teacher_count=3)

    def test_native_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [dict(input_tokens=i+1, output_tokens=8, request_id=str(i),
                         arrival_s=10+i) for i in range(3)]
            path, _, meta = rr.lane_trace(Path(tmp), "test", rows, 1.)
            self.assertIn("0.000000,1,8", path.read_text())
            args = rr.simulation_args(tmp, "colocated", "memory")
            cell = dict(scale=1., policy="fcfs")
            rec = rr.grid._make_record(args, "test", cell, meta, None, 1., "ok", "", "")
            self.assertEqual(rec["adjusted_tokens"], 0)
            self.assertEqual(rec["service_scale_s"], .04)

    def test_pool_cdf_with_repeats(self):
        cdf = dict(eligible_request_count=3,
                   empirical_cdf=dict(values_s=[1., 2.], cumulative_probabilities=[2/3, 1.]))
        expanded = report.expand_cdf(cdf)
        np.testing.assert_equal(expanded, [1., 1., 2.])
        pooled = report.pool_distribution([expanded, np.array([100.])])
        self.assertAlmostEqual(pooled["quantiles"]["values_s"][1], 97.06)
        with self.assertRaises(ValueError):
            report.merge(["test", "colocated", 2, "low", "v19"], {"0": None})

    def test_prior_ignores_response(self):
        rows = [dict(input_tokens=100, arrival_s=i, output_tokens=i) for i in range(3)]
        x = train.context(rows, "pd_disagg", 2., 2)
        rows[1]["output_tokens"] = 1024
        self.assertEqual(train.context(rows, "pd_disagg", 1., 1), x)
        self.assertNotEqual(train.context(rows, "colocated", 1., 1), x)

    def test_teacher_ties_and_incomplete_grid(self):
        import csv
        with self.assertRaises(ValueError):
            train.teacher_map({"azure_full": []})
        scales = {"low": 1., "medium": 2., "high": 4., "overload": 8.}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(train, "TEACHER", Path(tmp)),
              patch.dict(rr.grid.LOAD_SCALES, sg_fixture=scales)):
            for scenario in rr.grid.DEFAULT_SCENARIOS:
                folder = Path(tmp) / scenario
                folder.mkdir()
                with (folder / "summary.csv").open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow("scenario dataset load scale policy status requests completed preemptions reward".split())
                    for load, scale in scales.items():
                        for policy in rr.grid.DEFAULT_POLICIES:
                            writer.writerow([scenario, "sg_fixture", load, scale, policy,
                                             "ok", 2, 2, 0, -1.])
            profiles = {"sg_fixture": [dict(arrival_s=i, input_tokens=1) for i in range(2)]}
            self.assertEqual([v["action"] for v in train.teacher_map(profiles)], ["fcfs"] * 8)
            (folder / "summary.csv").write_text("")
            with self.assertRaises(ValueError):
                train.teacher_map(profiles)


class GateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.npz"
        self.config = dict(weights=str(self.path), context=[0., 0., 0.])
        weights = {}
        for i, n, m in ((0, 7, 2), (2, 2, 2), (4, 2, 4)):
            weights[f"{i}.weight"] = np.zeros((m, n))
            weights[f"{i}.bias"] = np.zeros(m)
        weights["4.bias"][1] = 4.
        np.savez(self.path, actions=ACTIONS, **weights)

    def test_causal_error(self):
        p = OnlineSizePredictor()
        for i in range(8):
            p.observe(4 if i % 2 else 1024, 1 if i % 2 else 200)
        self.assertFalse(p.beats_global())
        p.observe(1024, 200)
        self.assertTrue(p.beats_global())
        self.assertLess(p.stats()["conditional_mae"], p.stats()["global_mae"])
        p = OnlineSizePredictor()
        for i in range(12):
            p.observe(2**i, 1)
        self.assertFalse(p.beats_global())

    def test_event_stride_and_guard(self):
        for guard in (True, False):
            ctrl = PolicyController("v10", dict(
                gamma_fix=.1, predictor_mode="online_causal",
                expert_gate=dict(self.config, guard_sjf=guard)), k=4)
            reqs = [types.SimpleNamespace(request_id=str(i), prompt_token_ids=[1] * (i+2),
                                         arrival_time=i, num_computed_tokens=0) for i in range(2)]
            for r in reqs:
                ctrl.note_arrival(r)
            ctrl.gate.decide(ctrl, reqs[:1], [])
            ctrl.gate.decide(ctrl, reqs, [0] * 4)
            self.assertEqual(ctrl.gate.events, 0)
            for _ in range(5):
                ctrl.before_schedule(types.SimpleNamespace(waiting=reqs, running=[]))
            self.assertEqual(ctrl.gate.counts["fcfs" if guard else "sjf"], 2)
            self.assertFalse(ctrl.preempt_enabled)
            json.dumps(ctrl.stats())
        with self.assertRaises(ValueError):
            ExpertGate(dict(self.config, guard_sjf=True, sample=True))

    def test_ppo_parity_and_update(self):
        import torch
        torch.manual_seed(1)
        torch.set_num_threads(1)
        rows = [dict(context=[float(i), 0., 0.], action=a) for i, a in enumerate(ACTIONS)]
        actor = train.clone(rows)
        with self.assertRaises(AssertionError):
            train.save_actor(actor, self.path)
        checkpoint = self.path.with_name("trained.npz")
        train.save_actor(actor, checkpoint)
        train.save_actor(actor, checkpoint)
        gate = ExpertGate(dict(self.config, weights=str(checkpoint)))
        x = self.config["context"] + [0., 1., .2, .4]
        old = actor(torch.tensor(x)).detach().clone()
        np.testing.assert_allclose(gate.logits(x), old.numpy(), atol=1e-6)
        samples = [dict(dataset="a", scenario="pd_disagg", reward=-1.-i,
                        steps=[dict(x=x, action=i, logp=float(old.log_softmax(0)[i]))])
                   for i in range(2)]
        opt = torch.optim.Adam(actor.parameters(), lr=.001)
        self.assertEqual(train.update(actor, samples, opt)["decisions"], 2)
        self.assertFalse(torch.equal(actor(torch.tensor(x)), old))
        samples[1]["reward"] = -1.
        with self.assertRaises(ValueError):
            train.update(actor, samples, opt)


if __name__ == "__main__":
    unittest.main()
