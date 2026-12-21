"""Checks for PD clocks, deployment isolation and the admission-pair objective."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import servegen_calibration as cal
import servegen_heads as heads
import servegen_ranking as rank
import torch
from pd_times import STAGES, aggregate
from phase_gate import CROSS_FEATURES, PhaseGate, RankedResidual, crps


class V6Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prior = [[60, 10], [1000, 120]] * 16
        self.kernel = {"bandwidth": 0.5, "strength": 0.25}
        cal.pin(self.root / "prior.json", self.prior)

    def fixture(self):
        def step(pool, ids, a, b):
            schedule = Obj(pool_name=pool, requests=[Obj(request_id=i) for i in ids])
            return Obj(
                start_time_s=a,
                end_time_s=b,
                backend_step=Obj(schedule=schedule, finished_request_ids=ids),
            )

        reqs = [
            Obj(request_id="a", arrival_time_s=0, output_tokens=2),
            Obj(request_id="b", arrival_time_s=1, output_tokens=1),
        ]
        trace = Obj(
            entries=[step("prefill-0", "ab", 1, 3), step("decode-0", "a", 8, 11)],
            transfers=[
                Obj(payload="kv", request_ids=["a"], start_time_s=5, end_time_s=6)
            ],
            route_decisions=[
                Obj(stage="prefill_to_decode", request_id="a", decision_time_s=4)
            ],
        )
        return reqs, Obj(
            schedule_trace=trace,
            metrics=Obj(requests={"a": Obj(latency_s=11), "b": Obj(latency_s=2)}),
        )

    def test_handoff_spans_and_interpolated_tail(self):
        times = aggregate(*self.fixture())
        self.assertEqual(times["handoffs"], 1)
        self.assertEqual(times["blocked"], 1)
        self.assertEqual(times["kv_wait_mean_s"], 0.5)
        self.assertEqual(times["d_wait_mean_s"], 1)
        self.assertAlmostEqual(sum(times[s + "_mean_s"] for s in STAGES), 6.5)
        self.assertAlmostEqual(sum(times[s + "_tail_s"] for s in STAGES), 10.91)

    def test_inconsistent_clock_fails(self):
        r, t = self.fixture()
        t.schedule_trace.route_decisions[0].decision_time_s = 2
        with self.assertRaises(ValueError):
            aggregate(r, t)
        r, t = self.fixture()
        t.metrics.requests["a"].latency_s = 13
        with self.assertRaises(ValueError):
            aggregate(r, t)

    def test_cross_loss_has_no_direct_gradient_on_colocated_head(self):
        net = heads.SeparateHeads()
        x = torch.randn(3, len(CROSS_FEATURES))
        x[:, 2] = 0
        net(x).sum().backward()
        self.assertGreater(net.prefill.bias.grad.abs().sum().item(), 0)
        self.assertEqual(net.colocated.bias.grad.abs().sum().item(), 0)
        self.assertGreater(net.trunk[0].weight.grad.abs().sum().item(), 0)

    def test_export_matches_both_branches(self):
        model = heads.SeparateHeads()
        with torch.no_grad():
            model.colocated.bias[1] += 2
        for scenario in heads.sim.run.ROLES:
            co = scenario == heads.sim.CO
            file = self.root / "weights.npz"
            out = file.with_name(scenario + ".npz")
            heads.train.save(model.branch(scenario), out, CROSS_FEATURES)
            cfg = heads.sim.run.spec(self.root / "prior.json", scenario, True, out)
            gate = PhaseGate(cfg["phase_gate"], "colocated" if co else "prefill")
            x = torch.zeros(1, len(CROSS_FEATURES))
            x[0, 2] = float(co)
            a, logp = gate.policy(x[0].tolist())
            self.assertAlmostEqual(logp, model(x).log_softmax(1)[0, a].item(), places=6)

    def test_crps_form_is_exact_even_with_ties_and_censoring(self):
        w = [0.15, 0.45, 0.1, 0.3]
        model = RankedResidual(self.prior, self.kernel, w)
        model.observe(64, 8)
        model.observe(70, 40)
        for x, a, y in [(55, 0, 9), (700, 1, 140), (61, 10, 25), (10, 200, 3)]:
            v, p = model.distribution(x, a)
            self.assertAlmostEqual(p.sum(), 1.0)
            self.assertAlmostEqual(v @ p, model.predict(x, a)[0])
            mat = rank.crps_matrix(model, x, a, y)
            self.assertAlmostEqual(np.array(w) @ mat @ w, crps(v, p, y))
            self.assertGreaterEqual(np.linalg.eigvalsh(mat).min(), -1e-8)

    def test_bad_mixtures(self):
        for w in ([1.0], [0.1] * 4, [1.0, 1.0, -1.0, 0.0], [float("nan")] * 4):
            with self.assertRaises(ValueError):
                RankedResidual(self.prior, self.kernel, w)

    def test_permutation_replay_keeps_survivors_and_original_pairs(self):
        pairs = [[56, 1], [75, 22], [150, 80], [250, 6]]
        windows = {"a": {"pairs": [p.copy() for p in pairs], "seed": 82}}
        args = self.prior, self.kernel, windows, "decode"
        original = list(rank.replay(*args))
        permuted = list(rank.replay(*args, permute=True))
        self.assertEqual(len(permuted), 3)
        self.assertFalse(np.allclose(original, permuted))
        np.testing.assert_allclose(permuted, list(rank.replay(*args, permute=True)))
        self.assertEqual(windows["a"]["pairs"], pairs)

    def probe(self, i):
        cfg = heads.sim.run.phase.config("phase", self.root / "prior.json")[
            "phase_gate"
        ]
        cfg.update(local_residual=self.kernel, rank_probe=i)
        return PhaseGate(cfg, "colocated")

    def test_probe_swaps_only_one_slot_without_labels(self):
        q = [
            Obj(request_id=str(i), n=x, num_computed_tokens=0, arrival_time=i)
            for i, x in enumerate((55, 65, 1000))
        ]
        ctrl = Obj(k=4, now=4.0, _input_tokens=lambda r: r.n)
        runs = []
        for i in (-1, 0):
            gate = self.probe(i)
            gate.decide(ctrl, q, [])
            self.assertFalse(gate.history)
            gate.decide(ctrl, q, [None] * 3)
            first = min(gate.ranks, key=gate.ranks.get)
            gate.record_dispatch(Obj(num_scheduled_tokens={first: 1}))
            runs.append({"pools": {"colocated": gate.stats()}, "reward": float(i)})
        targets = {
            "0": {"input_tokens": 55, "output_tokens": 90},
            "1": {"input_tokens": 65, "output_tokens": 5},
        }
        sample = rank.paired_sample(*runs, "colocated", 0, targets)
        self.assertEqual(sample["gain"], 1.0)
        self.assertEqual(rank.score([sample], None)["regret"], 1.0)
        self.assertNotIn("costs", sample["state"])
        self.assertGreater(sample["costs"][0], sample["costs"][1])
        runs[1]["pools"]["colocated"]["trajectory"][0]["dispatch"] = ["0"]
        with self.assertRaises(ValueError):
            rank.paired_sample(*runs, "colocated", 0, targets)

    def test_actual_reward_can_override_the_cost_label(self):
        state = {
            "pair": [
                {"means": [8.0, 12.0, 8.0, 12.0], "pre": 0},
                {"means": [10.0] * 4, "pre": 0},
            ]
        }
        rows = [{"state": state, "costs": [11.0, 10.0], "gain": -1.0} for _ in range(2)]
        result = rank.learn(np.eye(4), rows)

        def logit(name):
            return rank.differences(rows[0]) @ result[name]

        self.assertGreater(logit("pair_order"), logit("pair_reward"))
        self.assertGreater(logit("pair_order"), logit("cdf_only"))

    def test_splits_and_missing_lock(self):
        self.assertEqual(set(rank.PROBES), {"teacher", "validation"})
        with self.assertRaises(ValueError):
            rank.lock(self.root)
        with self.assertRaises(ValueError):
            heads.validate(self.root, self.root, 1)

    def test_order_and_reward_ties_have_separate_denominators(self):
        state = {
            "pair": [
                {"means": [8.0, 12.0, 8.0, 12.0], "pre": 0},
                {"means": [10.0] * 4, "pre": 0},
            ]
        }
        rows = [
            {"state": state, "costs": [cost, 10.0], "gain": gain}
            for cost, gain in ((11, -1), (10, 2), (9, 0))
        ]
        result = rank.score(rows, [0, 1, 0, 0])
        self.assertEqual(result["comparable"], 1)
        self.assertEqual(result["cost_reward_conflicts"], 1)
        self.assertEqual(result["switches_vs_local"], 3)
        self.assertEqual(result["error"], 0.5)
        self.assertAlmostEqual(result["regret"], 1 / 3)

    def test_shorter_job_in_first_slot_reverses_reward_components(self):
        e = {"index": 0, "role": "decode", "costs": [1, 2], "gain": 1}
        base = {"parts": {"mean": 3, "tail": 1}}
        alt = {"parts": {"mean": 1, "tail": 2}}
        effects = rank.attribute(e, base, alt)
        self.assertTrue(effects["comparable"])
        self.assertEqual(effects["gain"], -1)
        self.assertEqual(effects["mean"], -2)
        self.assertEqual(effects["tail"], 1)
        with self.assertRaises(ValueError):
            rank.attribute(e, alt, base)


if __name__ == "__main__":
    unittest.main()
