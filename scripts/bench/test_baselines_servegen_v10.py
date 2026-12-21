"""Small matched-grid examples for the V10 baseline report."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import baselines_servegen_v10 as bench
import report_baselines_servegen_v10 as report


def sample(offset=1000):
    return [
        {
            "dataset": "azure_full",
            "start": offset,
            "scenario": "colocated",
            "queues": 1,
            "load": "high",
            "policy": m,
            "trajectory_source": m,
            "reward": float(m == "joint"),
            "preemptions": int(m == "srpt"),
            **dict.fromkeys((*report.report.METRICS, report.report.TPS), 100.0),
        }
        for m in report.METHODS
    ]


class BaselineTests(unittest.TestCase):
    def test_tradeoff(self):
        for deltas, expected in (
            ((1, 1, -1), "tie"),
            ((2, -1, 0), "win"),
            ((1, -2, 0), "loss"),
            ((3, -4, 0), "tradeoff"),
        ):
            self.assertEqual(report.outcome(deltas, 1), expected)

    def test_sign_and_units(self):
        rows = sample()
        rows[0].update(
            e2e_mean_s=98.0, e2e_p99_s=99.0, output_token_throughput_per_s=102.0
        )
        pairs = list(report.compare(rows))
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(r["pareto_win"] for r in pairs))
        self.assertTrue(all(r["outcome_1pct"] == "win" for r in pairs))
        rows[0].update(output_token_throughput_per_s=98.0)
        self.assertTrue(
            all(r["outcome_1pct"] == "tradeoff" for r in report.compare(rows))
        )

    def test_check_duplicate_or_partial_pairs(self):
        rows = sample() + sample(1500)
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                list(report.compare(bad))
        self.assertEqual(len(list(report.compare(rows))), 12)

    def test_windows_are_equally_weighted(self):
        rows = sample() + sample(1500)
        rows[0]["e2e_mean_s"] = 50
        rows[len(report.METHODS)]["e2e_mean_s"] = 300
        rows[len(report.METHODS) + 1]["e2e_mean_s"] = 300
        effects = report.report.summarize(rows, report.METHODS)
        overall = next(
            e
            for e in effects
            if e["reference"] == "fcfs"
            and e["dataset"] == e["load"] == e["scenario"] == "all"
            and not e["queues"]
            and e["start"] == -1
        )
        self.assertEqual(overall["e2e_mean_s_pct"], -25.0)
        self.assertEqual(overall["wins"], 2)

    def test_replay_checks_second_lane(self):
        key = ("azure_full", "colocated", 2, "high", 1000)
        lanes = {str(i): [0, {"result_json": str(i)}] for i in range(2)}
        policy = Mock()
        policy.policy.return_value = (1, 0.0)

        def read(p):
            return '{"lane":' + str(p) + "}"

        def pools(payload):
            step = {"x": [], "base_action": 1, "action": 1 - payload["lane"]}
            return {"main": {"phase_gate": {"role": "colocated", "trajectory": [step]}}}

        with (
            patch.object(bench.ext, "contexts", return_value=[key]),
            patch.object(
                bench.ev.ev, "lanes", return_value={(*key[:4], "joint"): lanes}
            ),
            patch.object(bench.train, "config"),
            patch.object(bench, "base_config"),
            patch.object(bench.ev, "gates", return_value={"colocated": policy}),
            patch.object(bench.ev, "replay"),
            patch.object(Path, "read_text", read),
            patch.object(
                bench.ext.phase.rr.grid, "policy_stats_by_pool", side_effect=pools
            ),
        ):
            for m in bench.ABLATIONS:
                self.assertEqual(bench.changed(Mock(root=Path(".")), 1000, m), [key])

    def test_report_generation(self):
        with TemporaryDirectory() as folder, patch("builtins.print"):
            path = Path(folder)
            report.save(path, sample())
            self.assertNotIn("__ROWS__", (path / "comparison.html").read_text())
            self.assertEqual(len(list(path.glob("*.csv"))), 5)
            stats = list(report.summaries(sample()))
            self.assertTrue(
                all(r["preemptions"] == int(r["policy"] == "srpt") for r in stats)
            )


if __name__ == "__main__":
    unittest.main()
