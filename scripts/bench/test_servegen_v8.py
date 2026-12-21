"""V8 action gates, set invariance, counterfactual signs and split boundaries."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import eval_servegen_v8 as ev
import servegen_calibration as cal
import servegen_v8 as study
import torch
import train_servegen_v8 as train
from batch_actor import ITEM_FEATURES, candidate_items
from phase_gate import ACTOR_FEATURES, PhaseGate
from report_phase_study import METRICS
from residual_actor import MARGIN, ResidualPolicy, accept


class V8Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)

    def batch(self):
        torch.manual_seed(42)
        n = len(ACTOR_FEATURES) + 1
        x = torch.randn(6, n, dtype=torch.float64)
        x[:, -1] = (x[:, -1] > 0).double()
        items = torch.randn(6, 4, len(ITEM_FEATURES), dtype=torch.float64)
        valid = torch.arange(4)[None, :] < torch.tensor([[2, 3, 4, 2, 3, 4]]).T
        y = torch.randn(6, 3, dtype=torch.float64) * 0.01
        return (x, items, valid), y

    def test_candidates_do_not_use_ids_or_future_lengths(self):
        rows = [
            (0.0, "a", 0.02, 600, 0.0, 1.0, 600, 0),
            (1.0, "b", 0.01, 300, 0.0, 1.0, 300, 0),
        ]
        after = [(a, "opaque" + i, *r) for a, i, *r in rows]
        first = candidate_items(rows, rows[::-1], 1, 2.0, None)
        self.assertEqual(first, candidate_items(after, after[::-1], 1, 2.0, None))
        self.assertEqual(first[0][-2:], [1.0, 0.0])
        self.assertEqual(first[1][-2:], [0.0, 1.0])
        self.assertEqual(len(first[0]), len(ITEM_FEATURES))

    def test_deepsets_padding_and_permutation(self):
        (x, items, valid), _ = self.batch()
        actor = train.ActorCritic(x, "sets")
        pred = actor(x, items, valid)
        items[~valid] = 100.0
        torch.testing.assert_close(actor(x, items.flip(1), valid.flip(1)), pred)
        self.assertFalse(torch.equal(actor(x, items * 0, valid), pred))
        other = train.ActorCritic(x, "multi")
        torch.testing.assert_close(other(x, items, valid), other(x, items * 0, valid))

    def test_conservative_thresholds(self):
        self.assertFalse(accept([MARGIN, 1, 1, 1], True))
        self.assertFalse(accept([1.0, -0.01, 1, 1], True))
        self.assertFalse(accept([1.0, 1, -1, 0], True))
        self.assertTrue(accept([1.0, 0, 1, 0], True))
        self.assertTrue(accept([1.0, -1, 0, 0], False))

    def test_component_orientation(self):
        row = {
            "state": {
                "x": [0],
                "features": [0.0] * len(ACTOR_FEATURES),
                "candidates": ["a", "b"],
                "items": [[0.0] * len(ITEM_FEATURES)] * 2,
            },
            "components": {
                "e2e_mean_n": 0.01,
                "e2e_p99_n": -0.005,
                "throughput": 0.02,
                "preemptions": 0.0,
                "unfinished": 0.0,
            },
            "delta_shortest": 0.025,
        }
        with (
            patch.object(train.heads, "gate", return_value={"phase_gate": {}}),
            patch.object(train, "PhaseGate") as gate,
        ):
            for action in (0, 1):
                gate.return_value.policy.return_value = (action, 0.0)
                _, y = train.tensors([row], "colocated", self.root, self.root)
                self.assertAlmostEqual(float(y.sum()), 0.025 * (1 - 2 * action))
            row["delta_shortest"] = 0.0
            with self.assertRaises(ValueError):
                train.tensors([row], "colocated", self.root, self.root)

    def test_numpy_export_and_override_both_directions(self):
        batch = self.batch()
        x, items, valid = batch[0]
        for name in train.METHODS:
            model = train.ActorCritic(x, name)
            with torch.no_grad():
                model.out.weight.zero_()
                model.out.bias.fill_(1.0)
            train.save(self.root, name, "prefill", model, batch)
            raw = (self.root / name / "prefill.npz").read_bytes()
            actor = ResidualPolicy(raw, ACTOR_FEATURES, "prefill")
            for base in (0, 1):
                a, p, _ = actor.decide(x[0, :-1], items[0, valid[0]].numpy(), base)
                self.assertIsNone(p)
                self.assertEqual(a, 1 - base)
            with self.assertRaises(ValueError):
                ResidualPolicy(raw, ACTOR_FEATURES, "decode")

    def test_paired_update_checks_logp_and_kl(self):
        batch = self.batch()
        x, items, valid = batch[0]
        model = train.fit(batch, "sets")
        train.save(self.root, "sets", "decode", model, batch)
        runtime = ResidualPolicy(
            (self.root / "sets/decode.npz").read_bytes(), ACTOR_FEATURES, "decode", 7
        )
        events = []
        for a, b, c in zip(x, items, valid, strict=True):
            base = int(a[-1])
            pick, lp, _ = runtime.decide(a[:-1], b[c].numpy(), base)
            events.append({"state": {"base_action": base, "action": pick, "logp": lp}})
        _, stats = train.update(model, batch, batch, events)
        self.assertLessEqual(max(stats["online_kl"], stats["teacher_kl"]), 0.02)
        events[0]["state"]["logp"] -= 1.0
        with self.assertRaises(AssertionError):
            train.update(model, batch, batch, events)

    def test_reversal_requires_same_candidates_and_cross_pool_prefix(self):
        event = {
            "t": 2.0,
            "x": [0],
            "candidates": ["a", "b"],
            "order": ["b", "a"],
            "pressure": [0],
            "prediction": [1, 2, 3, 4],
            "action": 0,
            "logp": None,
            "base_action": 1,
            "items": [[1], [2]],
            "dispatch": ["a"],
        }
        base = {
            "signature": "same",
            "reward": -0.5,
            "parts": {"mean": 0.5},
            "pools": {
                "decode": {"trajectory": [event]},
                "prefill": {"trajectory": [{"t": 1.0, "action": 0}]},
            },
        }
        alt = deepcopy(base)
        alt.update(reward=-0.6, parts={"mean": 0.6})
        other = alt["pools"]["decode"]["trajectory"][0]
        other.update(action=1, dispatch=["b"])
        pair = study.checked_event(base, alt, 0, "decode")
        self.assertTrue(pair["changed_set"])
        self.assertAlmostEqual(pair["delta_shortest"], -0.1)
        other["items"].reverse()
        with self.assertRaisesRegex(ValueError, "actor state mismatch"):
            study.checked_event(base, alt, 0, "decode")
        other["items"].reverse()
        alt["pools"]["prefill"]["trajectory"][0]["action"] = 1
        with self.assertRaisesRegex(ValueError, "other pool drift"):
            study.checked_event(base, alt, 0, "decode")

    def test_reject_overlaps_and_validation_gradients(self):
        for split in ("fresh", "validation", "azure", "burstgpt"):
            with self.assertRaises(ValueError):
                train.rows(self.root, self.root, split)
        manifest = json.loads(train.MANIFEST.read_text())
        manifest["fresh"][0] = cal.manifest()["teacher"][0]
        bad = self.root / "bad.json"
        bad.write_text(json.dumps(manifest))
        with patch.object(train, "MANIFEST", bad), self.assertRaises(ValueError):
            train.windows(self.root, "online")
        with self.assertRaises(ValueError):
            train.lock(self.root, self.root, self.root, final=True)

    def test_reference_required(self):
        cfg = {
            "mode": "arrival",
            "cross_pool": {"d_shortest": True},
            "batch_actor": {"items": True, "residual": {}},
            "local_residual": {},
        }
        with self.assertRaises(ValueError):
            PhaseGate(cfg, "prefill")

    def test_sensitivity_removes_both_loads_and_deployments(self):
        rows = [
            {
                "dataset": f"sg_m-small_{client}_600_{load}",
                "scenario": sc,
                "queues": 1,
                "load": load,
                "policy": name,
                "reward": client if name == "updated" else 0,
                **dict.fromkeys(METRICS, 1.0),
            }
            for client in (4, 40)
            for sc in ("pd_disagg", "colocated")
            for load in ("low", "high")
            for name in ev.MAIN
        ]
        checks = ev.sensitivity(rows)
        self.assertEqual(len(checks), 6)
        for row in checks:
            self.assertEqual(row["n"], 4 if row["scenario"] == "all" else 2)
            self.assertEqual(row["delta_reward"], 44 - row["excluded_client"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
