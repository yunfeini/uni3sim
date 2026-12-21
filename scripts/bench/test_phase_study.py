"""Fast, CPU-only checks for the phase-specific learning pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import run_phase_study as study
import train_phase_gate as train
from audit_phase_predictions import audit, concordance
from report_phase_study import by_load, deployment_rule, METRICS, PAIRS
from phase_gate import FEATURES, PhaseGate, ResidualEstimator


class PhaseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.prior = self.root / "prior.json"
        self.prior.write_text(json.dumps([[10, 50], [2000, 3]] * 16))
        self.control = SimpleNamespace(k=4, now=1., windows_finalized=0,
                                       _input_tokens=lambda r: r.prompt)
        self.reqs = [SimpleNamespace(request_id=str(i), prompt=size, arrival_time=.1*i,
                                     num_computed_tokens=0) for i, size in enumerate([2000, 10])]

    def gate(self, name, role):
        spec = study.config(name, self.prior)
        return PhaseGate(spec["phase_gate"], role)

    def test_survivors_and_cache_invalidation(self):
        m = ResidualEstimator([[10, y] for y in range(1, 9)])
        self.assertEqual(m.predict(10, 0)[0], 4.5)
        self.assertEqual(m.predict(10, 4)[0], 2.5)
        self.assertEqual(m.predict(10, 99)[0], 1.)
        m.observe(10, 20)
        self.assertGreater(m.predict(10, 4)[0], 2.5)
        with self.assertRaises(ValueError):
            ResidualEstimator([[2, 1]] * 7)

    def test_discrete_confidence_matches_survival_mean(self):
        model = ResidualEstimator([[10, 1], [10, 4], [1000, 90]] * 20)
        v, p = model.distribution(10, 1)
        self.assertAlmostEqual(float(v @ p), model.predict(10, 1)[0])
        short = (0., "a", 0., 0, 0., 0., 10, 1)
        long = (0., "b", 0., 0, 0., 0., 1000, 1)
        self.assertGreater(model.shorter_probability(short, long), .6)
        self.assertAlmostEqual(model.shorter_probability(short, short), .5)
        self.assertAlmostEqual(model.shorter_probability(short, long)
                               + model.shorter_probability(long, short), 1.)

    def test_confidence_guard_does_not_override_known_prefill(self):
        # The saving in prompt work is smaller than the output range.
        self.reqs[0].prompt = 1500
        for role in ("prefill", "colocated"):
            gate = self.gate("phase", role)
            gate.min_probability = 1.
            gate.decide(self.control, self.reqs, [0]*3)
            self.assertEqual(gate.reorders, int(role == "prefill"))
            self.assertEqual(gate.guarded, int(role == "colocated"))

    def test_pool_separation(self):
        pre = self.gate("phase", "prefill")
        pre.observe(10, 1)
        self.assertEqual(pre.updates, 0)
        pre.decide(self.control, self.reqs, [0]*3)
        self.assertEqual(pre.ranks["1"], 0)
        self.assertAlmostEqual(pre.history[0]["x"][5], .995)
        for r in self.reqs:
            r.num_computed_tokens = r.prompt
        dec = self.gate("phase", "decode")
        dec.observe(10, 47)
        dec.decide(self.control, self.reqs, [0]*3)
        # The longer prompt predicts a shorter response, so it keeps priority.
        self.assertEqual(dec.events, 0)
        self.reqs[0].arrival_time = .3
        dec.decide(self.control, self.reqs, [0]*3)
        self.assertEqual(dec.ranks["0"], 0)
        self.assertEqual(dec.updates, 1)
        self.assertEqual(dec.history[0]["x"][6], 0)

    def test_events_and_window(self):
        for clock, counts in (("event", 3), ("window", 2)):
            gate = self.gate("phase", "prefill")
            gate.clock = clock
            gate.decide(self.control, self.reqs, [0]*4)
            gate.decide(self.control, self.reqs[:1], [])
            self.assertEqual(gate.events, 0)
            for w in (0, 0, 1):
                self.control.windows_finalized = w
                gate.decide(self.control, self.reqs, [0]*3)
            self.assertEqual((gate.events, len(gate.history)), (3, counts))
            gate.decide(self.control, self.reqs, [0]*4)
            self.assertFalse(gate.ranks)

    def test_order_difference_beyond_admission(self):
        first = SimpleNamespace(request_id="a", prompt=1, arrival_time=-.1, num_computed_tokens=0)
        gate = self.gate("phase", "prefill")
        gate.decide(self.control, [first, *self.reqs], [0]*3)
        self.assertEqual(gate.events, 0)
        gate.decide(self.control, [first, *self.reqs], [0]*2)
        self.assertEqual(gate.events, 1)

    def test_pairing_and_teacher_labels(self):
        key = ("test", "pd_disagg", 1, "high")
        policies = {k: dict(reward=v, pools={r: dict(trajectory=[dict(x=[0.]*len(FEATURES))])
                    for r in ("prefill", "decode")}) for k, v in
                    zip(study.FIXED, [-1., -.8, -.7, -.6])}
        table = train.build_map({key: policies})
        self.assertEqual(len(table), 4)
        gains = [r["gap"] for r in table if r["role"] == "prefill"]
        self.assertGreater(gains[0], 0)
        self.assertLess(gains[1], 0)
        policies.pop("response")
        with self.assertRaises(ValueError):
            train.build_map({key: policies})

    def test_numpy_logp_and_ppo(self):
        table = [dict(gap=.1, states=[[.1]*len(FEATURES)], p_shortest=.65)]
        batch = train.teacher_batch(table)
        actor = train.clone(batch)
        path = self.root / "bc.npz"
        train.save(actor, path)
        group = {}
        for s in range(5):
            cfg = study.config("bc2", self.prior, path, s)["phase_gate"]
            gate = PhaseGate(cfg, "prefill")
            gate.decide(self.control, self.reqs, [0]*3)
            group[str(s)] = dict(reward=-1.+.02*s, pools={"prefill": gate.stats()})
        opt = torch.optim.Adam(actor.parameters(), lr=.002)
        stats = train.update(actor, opt, batch, {"test": group}, .25)
        # The central reward equals its leave-one-out baseline.
        self.assertEqual(stats["informative"], 4)
        self.assertGreater(stats["max_probability_shift"], 0)
        self.prior.write_text("[]")
        with self.assertRaises(ValueError):
            PhaseGate(cfg, "decode")

    def test_split(self):
        idx = [set(range(i, i+study.BLOCK)) for i in
               (*study.TRAIN, study.TEST, study.FOLLOWUP, study.CHECKPOINT)]
        self.assertEqual(len(set.union(*idx)), len(idx)*study.BLOCK)
        self.assertGreaterEqual(min(set.union(*idx)), 144)

    def test_audit_uses_frozen_prior(self):
        rows = [dict(input_tokens=5, output_tokens=10)] * 144
        rows += [dict(input_tokens=5, output_tokens=99)] * study.BLOCK
        result = audit(rows, 144, "decode")
        self.assertEqual(result["predicted_remaining"], 9)
        self.assertEqual(result["observed_remaining"], 98)
        self.assertIsNone(result["conditional_concordance"])
        self.assertEqual(concordance([1, 1, 2], [1, 2, 2]), .75)
        with self.assertRaises(ValueError):
            audit(rows, 143, "decode")

    def test_paired_load_breakdown(self):
        rows = [dict(queues=q, load="high", dataset="test", scenario=s,
                     policy=p, reward=q if p == "ppo2" else 0., **dict.fromkeys(METRICS, 1.))
                for q in (1, 2) for s in study.rr.grid.DEFAULT_SCENARIOS
                for p in sorted({name for pair in PAIRS for name in pair})]
        effects = [r for r in by_load(rows) if r["scenario"] == "all"
                   and r["policy"] == "ppo2" and r["reference"] == "bc2"]
        self.assertEqual([(r["queues"], r["wins"], r["delta_reward"]) for r in effects],
                         [(1, 2, 1.), (2, 2, 2.)])

    def test_rule_is_independent_of_evaluation_rewards(self):
        rows = [dict(scenario=s, policy=p, reward=i)
                for s in ("colocated", "pd_disagg")
                for i, p in enumerate(("prompt", "phase", "ppo2"))]
        selected = deployment_rule(rows)
        self.assertEqual([r["reward"] for r in selected], [0, 1])
        self.assertEqual(rows[0]["policy"], "prompt")


if __name__ == "__main__":
    unittest.main()
