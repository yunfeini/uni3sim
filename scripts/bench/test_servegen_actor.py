"""Offline invariants for V7 deployment, supervision and on-policy updates."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import servegen_actor as study
import servegen_calibration as cal
import servegen_data as sg
import torch
import train_servegen_actor as training
from batch_actor import BATCH_FEATURES, BatchPolicy, batch_features
from phase_gate import ACTOR_FEATURES, PhaseGate


class ActorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cal.pin(self.root / "prior.json", [[100, 50], [20, 10]] * 8)

    def config(self):
        cfg = study.sim.run.spec(self.root / "prior.json", study.sim.PD, True)[
            "phase_gate"
        ]
        cfg.update(
            freeze_estimator=False,
            local_residual={"bandwidth": 0.5, "strength": 0.25},
            batch_actor={},
        )
        return cfg

    def rows(self):
        rows = []
        for i in range(12):
            v = np.zeros(len(ACTOR_FEATURES))
            v[5] = i % 2
            v[-1] = i / 12
            rows.append(
                {
                    "state": {"features": v.tolist()},
                    "reward": -1.0,
                    "alternate": -1.01,
                    "delta_shortest": 0.01 if i % 2 else -0.01,
                }
            )
        return rows

    def test_age_and_order_without_set_change(self):
        rows = [(0, "a", 0.4, 4, 0, 1, 4, 0), (1, "b", 0.1, 1, 0, 1, 1, 0)]

        def features(n):
            return dict(
                zip(
                    BATCH_FEATURES,
                    batch_features(rows, rows[::-1], n, 2, None, [1] * 4, 0),
                    strict=True,
                )
            )

        self.assertEqual(features(2)["replaced_fraction"], 0)
        self.assertGreater(features(2)["prefix_saving"], 0)
        self.assertEqual(features(2)["batch_saving"], 0)
        self.assertEqual(features(1)["replaced_fraction"], 1)
        self.assertGreater(features(1)["age_deferred"], 0)
        self.assertEqual(
            features(1)["pressure_x_prefix"], 3 * features(1)["prefix_saving"]
        )

    def test_one_role_intervention_precedes_labels(self):
        def step(role, flip):
            cfg = self.config()
            if flip:
                cfg["batch_actor"]["flip"] = ["decode", 0]
            g = PhaseGate(cfg, role)
            if role == "prefill":
                g.set_feedback([1.0, 1.0, 0.0], True)
            q = [
                Obj(request_id=str(i), arrival_time=i, n=x, num_computed_tokens=0)
                for i, x in enumerate((100, 20))
            ]
            g.decide(
                Obj(k=4, now=1.0, windows_finalized=0, _input_tokens=lambda r: r.n),
                q,
                [None] * 3,
            )
            self.assertEqual(len(g.history[0]["features"]), len(ACTOR_FEATURES))
            return g.history[0]

        base = step("decode", False)
        self.assertEqual(base["action"], 1)
        self.assertEqual(step("decode", True), {**base, "action": 0, "logp": None})
        self.assertEqual(step("prefill", True), step("prefill", False))

    def test_no_window_or_mixed_interventions(self):
        for change in ({"clock": "window"}, {"rank_probe": 0}, {"sample_seed": 7}):
            with self.assertRaises(ValueError):
                PhaseGate({**self.config(), **change}, "decode")

    def test_independent_export_and_reproducible_sampling(self):
        rows = self.rows()
        model = training.fit(rows)
        training.export(model, self.root, "decode", rows)
        p = self.root / "decode.npz"
        with self.assertRaises(ValueError):
            BatchPolicy(p.read_bytes(), ACTOR_FEATURES, "prefill")
        cfg = self.config()
        cfg["batch_actor"] = {
            "decode": {"path": str(p), "sha256": sg.sha(p)},
            "seed": 133,
        }
        a, b = PhaseGate(cfg, "decode"), PhaseGate(cfg, "decode")
        self.assertIsNone(PhaseGate(cfg, "prefill").batch_policy)
        x, _ = training.tensors(rows)
        for v, z in zip(x, model(x).detach(), strict=True):
            act, lp = a.batch_policy(v.numpy())
            self.assertEqual((act, lp), b.batch_policy(v.numpy()))
            self.assertAlmostEqual(
                lp, torch.nn.functional.logsigmoid((2 * act - 1) * z).item(), places=10
            )
        cfg["batch_actor"]["decode"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            PhaseGate(cfg, "decode")

    def test_signed_preferences_and_mask(self):
        rows = self.rows()
        x, g = training.tensors(rows)
        for full in (False, True):
            a = training.fit(rows, full)
            self.assertTrue(torch.equal(a(x) > 0, g > 0))
            if not full:
                x2 = x.clone()
                x2[:, -len(BATCH_FEATURES) :] += 1.1
                torch.testing.assert_close(a(x2), a(x))
        rows[0]["delta_shortest"] = 1e-10
        self.assertEqual(training.tensors(rows)[1][0].item(), 0.0)

    def test_online_gradient_direction_kl_and_behavior_check(self):
        rows = self.rows()
        actor = training.fit(rows)
        x, _ = training.tensors(rows)
        fresh = self.rows()
        for r, z in zip(fresh, actor(x).detach(), strict=True):
            r["state"].update(action=1, logp=torch.nn.functional.logsigmoid(z).item())
            r["delta_shortest"] *= -1
        updated, stats = training.improve(actor, rows, fresh)
        for k in ("kl", "teacher_kl"):
            self.assertLessEqual(stats[k], training.KL_LIMIT)
        self.assertGreater(stats["paired_objective_gain"], 0)
        self.assertFalse(torch.equal(actor(x), updated(x)))
        fresh[0]["state"]["logp"] -= 0.1
        with self.assertRaises(AssertionError):
            training.improve(actor, rows, fresh)

    def test_split_and_action_independent_probe_schedule(self):
        self.assertEqual(study.indices(0), [])
        self.assertEqual(study.indices(3), [0, 1, 2])
        for i in range(17):
            self.assertEqual(
                study.indices(i, "online"),
                [j for j in study.indices(17, "online") if j < i],
            )
        with self.assertRaises(ValueError):
            training.read_rows(self.root, self.root, "validation")
        with self.assertRaises(ValueError):
            study.sample(self.root, self.root, self.root, "validation", 2)
        with self.assertRaises(ValueError):
            study.lock(self.root, self.root, "online")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
