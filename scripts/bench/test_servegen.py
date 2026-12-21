"""Regression checks for the external-test boundary and ServeGen protocol."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import report_servegen as report
import run_servegen as run
import servegen_data as sg
import train_servegen as fit
from phase_gate import CROSS_FEATURES, PhaseGate


class ServeGenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_disjoint_client_windows_and_native_sampling(self):
        a = sg.prepare(self.root)
        b = sg.prepare(self.root)
        self.assertEqual(a, b)
        identities = {(s["model"], s["client"]) for s in a["windows"].values()}
        self.assertEqual(len(identities), 9)
        self.assertEqual(len(a["prior"]), 144)
        for name, s in a["windows"].items():
            sg.require_training_source(name)
            self.assertEqual(s["pmf_timestamp"], (s["timestamp"] // 21600) * 21600)
            if s["stage"] != "prior":
                t = [r["arrival_s"] for r in s["rows"]]
                self.assertEqual(t, sorted(t))
                self.assertEqual(len(t), 24)
                self.assertGreater(s["scale"], 0)
        (self.root / "prior.json").write_text("[]")
        with self.assertRaises(ValueError):
            sg.prepare(self.root)

    def test_training_never_calls_test_loader(self):
        with (
            patch.object(run.phase, "sources", side_effect=AssertionError),
            patch.object(
                run.phase.rr.grid, "_load_full_trace", side_effect=AssertionError
            ),
            patch.object(run.phase, "run_stage") as stage,
        ):
            run.train_stage(self.root, "teacher", 1)
            opts = stage.call_args.kwargs
            ds = sg.identity("teacher", 0)
            block, factor, prior, _ = opts["data_provider"](ds, "high", 0)
            self.assertEqual(factor, 1.0)
            self.assertTrue(all(r["request_id"].startswith(ds) for r in block))
            self.assertEqual(prior, self.root / "prior.json")
            with self.assertRaises(ValueError):
                opts["data_provider"](sg.identity("online", 0), "high", 0)

    def test_old_dataset_rejected(self):
        for ds in (*run.phase.SOURCES, "BurstGPT", "AZURE", None):
            with self.assertRaises(ValueError):
                sg.require_training_source(ds)
        with self.assertRaises(ValueError):
            fit.expected_keys("reference")
        with self.assertRaises(ValueError):
            run.train_stage(self.root, "test", 1)

    def test_legacy_training_fails_before_reading_test_rows(self):
        with (
            patch.object(run.phase, "sources", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            run.phase.run_stage(self.root, "teacher", {}, 1)
        path = self.root / "bad.jsonl"
        path.write_text(
            json.dumps({"key": ["azure_full", "pd_disagg", 1, "high", "d0_-1"]})
        )
        with self.assertRaises(ValueError):
            fit.train.episodes(path)

    def test_evaluation_requires_frozen_manifest(self):
        with patch.object(run, "external_block", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                run.test_stage(self.root, "reference", 1)
            for f in run.FROZEN_FILES:
                (self.root / f).write_text("original")
            run.freeze(self.root)
            run.verify_frozen(self.root)
            (self.root / "sg_bc.npz").write_text("modified")
            with self.assertRaises(ValueError):
                run.test_stage(self.root, "actors", 1)

    def test_no_output_update_or_downstream_leak(self):
        prior = self.root / "prior.json"
        prior.write_text(json.dumps([[10, 50], [2000, 90]] * 16))
        cfg = run.spec(prior, "colocated", False, flip=0)["phase_gate"]
        gate = PhaseGate(cfg, "colocated")
        before = gate.estimator.predict(10, 0)
        gate.observe(10, 4096)
        self.assertEqual(gate.estimator.predict(10, 0), before)
        self.assertEqual(gate.updates, 0)
        reqs = [
            Obj(request_id=str(i), arrival_time=0.1 * i, n=n, num_computed_tokens=0)
            for i, n in enumerate([2000, 10])
        ]
        gate.decide(
            Obj(k=4, now=0.3, _input_tokens=lambda r: r.n, windows_finalized=0),
            reqs,
            [],
        )
        gate.record_dispatch(Obj(num_scheduled_tokens={"1": 10, "0": 2000}))
        s = gate.history[0]
        self.assertEqual(len(s["x"]), len(CROSS_FEATURES))
        self.assertEqual(s["x"][-5:], [0.0] * 5)
        self.assertEqual(s["dispatch"], ["1", "0"])
        self.assertTrue(s["action"])
        self.assertIsNone(s["logp"])

    def test_mixed_manifest_fails_before_payload_access(self):
        (self.root / "teacher").mkdir()
        path = self.root / "teacher/lanes.jsonl"
        path.write_text(
            json.dumps({"key": ["burstgpt2_full", "colocated", 1, "high", "d0_0"]})
        )
        with self.assertRaises(ValueError):
            fit.checked_episodes(self.root, "teacher", {})

    def test_reversal_requires_same_state_and_two_informative_effects(self):
        events = []
        for index in range(3):
            for d in (0, 1):
                x = [0.0] * len(CROSS_FEATURES)
                x[CROSS_FEATURES.index("d_shortest")] = d
                events.append(
                    {
                        "dataset": "sg_example",
                        "index": index,
                        "d": d,
                        "role": "prefill",
                        "state": {"x": x, "t": d if index == 2 else 0},
                        "used": index == 0 or d == 1,
                        "delta_shortest": 2 * d - 1,
                    }
                )
        (self.root / "teacher_map.json").write_text(json.dumps(events))
        with patch.dict(run.TEST_METHODS, actors=()):
            rows = list(report.interactions(self.root))
        self.assertEqual([r["index"] for r in rows], [0, 1])
        self.assertEqual([r["reversal"] for r in rows], [True, False])

    def test_prediction_audit_keeps_servegen_prior_fixed(self):
        data = {"prior": [[10, 8]] * 16, "windows": {}}
        (self.root / "servegen.json").write_text(json.dumps(data))
        rows = [{"input_tokens": 10, "output_tokens": v} for v in (1, 90, 110)]
        with patch.object(run, "external_block", return_value=rows):
            scores = list(report.predictions(self.root))
        for row in scores:
            decode = row["role"] == "decode"
            self.assertEqual(row["predicted"], 8 - int(decode))
            self.assertEqual(row["n"], 3 - int(decode))


if __name__ == "__main__":
    unittest.main()
