"""Regression tests for split integrity, V19 parity and one-shot upper bounds."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import ceiling_servegen_v12 as ceiling
import numpy as np
import regime_servegen_v12 as regime
import report_servegen_v12 as report

from src.serving.schedule.policy import scheduler

exp = report.exp


def profiles():
    return {
        i: {
            "gamma": 1.0 + i,
            "prefill": {"log_q": [i] * 6},
            "decode": {"log_q": [i * 2] * 6},
        }
        for i in range(9)
    }


def fixture(split):
    rng = np.random.default_rng(123)
    teacher = split == "teacher"
    return [
        dict(
            client=i,
            split=split,
            load=l,
            method=m,
            reward=float(rng.normal()),
            **{k: float(1 + rng.uniform()) for k in report.audit.METRICS},
            wall_tps=1.0,
        )
        for i in (range(6) if teacher else range(6, 9))
        for l in exp.cal.LOADS
        for m in (exp.METHODS if teacher else (*exp.METHODS, "U0"))
    ]


class StudyTests(unittest.TestCase):
    def test_clients_and_repeats(self):
        split = exp.entries()
        self.assertEqual([len(split[s]) for s in ("teacher", "validation")], [12, 6])
        client = exp.stream("validation", *split["validation"][0])
        self.assertEqual(len(client["rows"]), exp.WINDOWS * exp.N)
        for level in exp.cal.LOADS:
            self.assertEqual(client["levels"][exp.WARM :].count(level), 6)
        for i, r in enumerate(client["rows"]):
            self.assertEqual(int(r["arrival_s"] // exp.PERIOD), i // exp.N)

    def test_dbs_parity(self):
        samples = np.random.RandomState(12).lognormal(size=(8, 12))
        key = report.g8.encode(samples)
        self.assertEqual(len(key["features"]), 147)
        self.assertEqual(len(key["means"]), 8)
        self.assertAlmostEqual(sum(key["weights"]), 1.0)
        self.assertGreater(np.ptp(key["weights"]), 1e-3)
        self.assertTrue(np.all(np.diff(key["log_q"]) >= 0))

    def test_no_targets_in_map(self):
        teacher = fixture("teacher")
        valid = fixture("validation")
        keys = profiles()
        queries = {k: keys[k] for k in range(6, 9)}
        model = report.build_map(teacher, keys)
        pred = report.choose(model, queries)
        self.assertEqual(pred, report.choose(json.loads(json.dumps(model)), queries))
        for r in valid:
            r["reward"] *= -10
        self.assertEqual(pred, report.choose(model, queries))
        with self.assertRaises(ValueError):
            report.build_map(teacher + valid, keys)
        with self.assertRaises(ValueError):
            report.choose(model, {1: keys[1]})
        with self.assertRaises(ValueError):
            report.build_map(teacher[:-1], keys)

    def test_risk_and_ceiling(self):
        valid = report.panel(fixture("validation"), "validation")
        model = report.build_map(fixture("teacher"), profiles())
        plans = report.plans(model, valid, [])
        result = {k: report.summarize(valid, p) for k, p in plans.items()}
        for rule in ("UB", "SA", "SS", "best_load", "best_client", "train_fixed"):
            self.assertLessEqual(
                result[rule]["delta"], result["best_cell"]["delta"] + report.TOL
            )
        self.assertEqual(result["safe"]["violations"], 0)

    def test_gamma_uses_actual_samples(self):
        groups = [
            [
                {"x": 200, "y": 17, "handed_off": True},
                {"x": 300, "y": 20, "handed_off": True},
            ]
        ] * 2
        report.audit.check_updates(
            groups, "prefill-0", "UB", [{"samples": 2, "gamma": 10}]
        )
        with self.assertRaises(ValueError):
            report.audit.check_updates(
                groups, "prefill-0", "UB", [{"samples": 2, "gamma": 0.3}]
            )

    def test_gamma_collision_cannot_improve_ceiling(self):
        valid = report.panel(fixture("validation"), "validation")
        shared = regime.grouped(valid, {c: 10 for c, _ in valid})
        individual = regime.grouped(valid, {c: c for c, _ in valid})
        for level in report.LEVELS:
            self.assertEqual(len({v for (_, l), v in shared.items() if l == level}), 1)
        self.assertLessEqual(
            report.summarize(valid, shared)["delta"],
            report.summarize(valid, individual)["delta"] + report.TOL,
        )

    def test_deferral_allows_service_and_restores_target(self):
        controller = SimpleNamespace(
            before_schedule=lambda s: None, release_held=lambda s: None, phase_gate=None
        )
        waiting = [SimpleNamespace(request_id=r) for r in ("a", "b")]
        q = type(
            "Queue",
            (list,),
            {"remove_request": list.remove, "add_request": list.append},
        )(waiting)
        s = scheduler.PolicyScheduler.__new__(scheduler.PolicyScheduler)
        s.controller = controller
        s.waiting = q
        s._pd_admission_probe = {"a"}
        with patch.object(
            scheduler._SchedulerBase,
            "schedule",
            lambda s: tuple(r.request_id for r in s.waiting),
            create=True,
        ):
            self.assertEqual(s.schedule(), ("b",))
            self.assertEqual(set(s.schedule()), {"a", "b"})
            q.clear()
            q.append(waiting[0])
            s._pd_admission_probe = {"a"}
            self.assertEqual(s.schedule(), ("a",))

    def test_information_requires_two_complete_branches(self):
        rows = [
            {
                "client": 1,
                "load": "low",
                "kind": "P",
                "index": i,
                "decode": d,
                "gain": float((i == 0) == (d == "A")),
            }
            for i in (0, 1)
            for d in ("A", "S")
        ]
        self.assertEqual(ceiling.information(rows)[0]["extra"], 0.5)
        with self.assertRaises(ValueError):
            ceiling.information(rows[:-1])

    def test_probe_empty_or_contaminated(self):
        group = []
        for i in range(exp.N):
            group.append(
                {
                    "arrival": 0.0,
                    "finish": 1.0,
                    "p_start": 0.0,
                    "p_end": 0.1,
                    "handoff": 0.1,
                    "x": i + 1,
                    "y": 2,
                    "handed_off": True,
                    "e2e": 1.0,
                    "ttft": 0.1,
                    "tpot": 0.9,
                    **dict.fromkeys(report.audit.STAGES, 0.0),
                }
            )
        groups = [[dict(p) for p in group] for _ in ceiling.trial.ACTIONS]
        rows, choices = ceiling.evaluate(groups)
        self.assertEqual(sum(r["changed"] for r in rows), 0)
        self.assertTrue(all(r["gain"] == 0 for r in choices))
        groups[-1][0]["finish"] += 0.1
        with self.assertRaises(ValueError):
            ceiling.evaluate(groups)


if __name__ == "__main__":
    unittest.main()
