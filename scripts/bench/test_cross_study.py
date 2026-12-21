"""Small causal and statistical checks independent of vLLM workers."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
import unittest

import numpy as np

import calibrate_cross as calibration
import cross_study as study
import report_cross
import train_cross as train
from phase_gate import AdaptiveResidual, CROSS_FEATURES, PhaseGate, crps
from train_interaction import paired_targets


class CrossTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prior = Path(tmp.name) / "history.json"
        self.prior.write_text(json.dumps([[10, 80], [2000, 6]] * 12))
        self.ctrl = Obj(k=4, now=.3, windows_finalized=0, _input_tokens=lambda r:r.n)
        self.queue = [Obj(request_id=str(i), arrival_time=.1*i, n=n, num_computed_tokens=0)
                      for i, n in enumerate([2000, 10])]

    def gate(self, d=True, flip=None, role="prefill"):
        return PhaseGate(study.cross_spec(self.prior, d, flip=flip)["phase_gate"], role)

    def step(self, gate, pressure=(1., .25, .75)):
        gate.set_feedback(pressure, True)
        gate.decide(self.ctrl, self.queue, [])
        ids = sorted(("0", "1"), key=lambda rid:gate.ranks.get(rid, 0))
        gate.record_dispatch(Obj(num_scheduled_tokens=dict.fromkeys(ids, 1)))

    def run_pair(self, d=True):
        result = []
        for i in (None, 1):
            g = self.gate(d, i)
            self.step(g)
            self.step(g, (1., 1., 0.))
            self.step(g)
            result.append(dict(signature="same", reward=-1. if i is None else -.8,
                               pools=dict(prefill=g.stats())))
        return result

    def test_feedback_and_intervention(self):
        a, b = self.run_pair()
        p = train.pair(a, b, 1)
        self.assertAlmostEqual(p["delta_shortest"], .2)
        self.assertTrue(p["changed_order"])
        self.assertFalse(p["changed_set"])
        self.assertEqual(len(p["state"]["x"]), len(CROSS_FEATURES))
        self.assertEqual(p["state"]["x"][-5:], [1., 1., 1., 0., 1.])
        self.assertEqual([x["action"] for x in b["pools"]["prefill"]["trajectory"]], [0, 1, 0])

    def test_mismatched_prefix(self):
        a, b = self.run_pair()
        b["pools"]["prefill"]["trajectory"][0]["action"] = 1
        with self.assertRaises(ValueError):
            train.pair(a, b, 1)
        a, b = self.run_pair()
        b["pools"]["prefill"]["trajectory"][1]["t"] += 1
        with self.assertRaises(ValueError):
            train.pair(a, b, 1)
        b["signature"] = "other"
        with self.assertRaises(ValueError):
            train.pair(a, b, 1)

    def test_missing_or_invalid_context(self):
        g = self.gate()
        with self.assertRaises(ValueError):
            g.decide(self.ctrl, self.queue, [])
        for x in [(0., -1., 1.), (math.nan, 0., 0.), (.5,)]:
            with self.assertRaises(ValueError):
                g.set_feedback(x, False)
        with self.assertRaises(ValueError):
            self.gate(role="decode").set_feedback((0, 0, 0), False)

    def test_no_P_intervention_on_D(self):
        for d in (False, True):
            g = self.gate(d, flip=0, role="decode")
            g.decide(self.ctrl, self.queue[::-1], [])
            self.queue[0].arrival_time = .25
            g.decide(self.ctrl, self.queue, [])
            self.assertEqual(g.history[-1]["action"], int(d))
            self.assertIsNotNone(g.history[-1]["logp"])

    def test_across_D_alignment(self):
        rows = [dict(dataset="s", d=int(d), **train.pair(*self.run_pair(d), 1))
                for d in (False, True)]
        rows[1]["delta_shortest"] *= -1
        x, y, target, rev = paired_targets(rows)
        self.assertTrue(rev.item())
        self.assertAlmostEqual(target.item(), -3)
        rows[0]["state"]["candidates"].reverse()
        with self.assertRaises(ValueError):
            paired_targets(rows)

    def test_event_baseline(self):
        e = dict(state=dict(logp=math.log(.8)), reward=-.75, alternate=-1.25)
        self.assertAlmostEqual(train.event_advantage(e), .1)
        e.update(reward=-1.25, alternate=-.75, state=dict(logp=math.log(.2)))
        self.assertAlmostEqual(train.event_advantage(e), -.4)
        self.assertAlmostEqual(.8*.1+.2*train.event_advantage(e), 0.)

    def test_crps(self):
        x, p = np.array([7., 4., 9., 4.]), np.array([.3, .2, .1, .4])
        for y in (0., 4., 8., 100.):
            expected = p @ abs(x-y) - (p @ abs(x[:, None]-x) @ p)/2
            self.assertAlmostEqual(crps(x, p, y), expected)

    def test_adaptive_residual(self):
        m = AdaptiveResidual([[10, 2]]*16, [[10, 91]]*16, 1)
        self.assertEqual(m.recent_weight, .5)
        m.observe(10, 91)
        self.assertAlmostEqual(m.log_odds, 1.)
        for _ in range(20):
            m.observe(10, 2)
        self.assertLess(m.recent_weight, .5)
        for a in (0, 1, 2, 100):
            values, mass = m.distribution(10, a)
            self.assertAlmostEqual(sum(mass), 1.)
            self.assertAlmostEqual(m.predict(10, a)[0], values @ mass)

    def test_temporal_separation(self):
        rows = [dict(input_tokens=10, output_tokens=1+i%6) for i in range(study.TEST)]
        with self.assertRaises(ValueError):
            calibration.fit(rows)
        size, scores, data = calibration.fit(rows[:calibration.CUTOFF])
        self.assertEqual(len(data), size)
        self.assertIn(size, scores)
        self.assertTrue(max(calibration.FOLDS)+study.study.BLOCK <= calibration.CUTOFF < study.TEST)
        self.assertLess(study.TEST+study.study.BLOCK, study.REPLICATION)

    def test_report_checks(self):
        base = dict(dataset="d", block=416, queues=1, load="high", scenario="pd_disagg",
                    **dict.fromkeys(report_cross.METRICS, 1.))
        a = dict(base, policy="cross_bc", reward=-1.)
        b = dict(base, policy="cross_ppo", reward=-.9)
        self.assertEqual(list(report_cross.effects([a,b], "m"))[0]["wins"], 1)
        with self.assertRaises(ValueError):
            list(report_cross.effects([a,b,b], "m"))


if __name__ == "__main__":
    unittest.main()
