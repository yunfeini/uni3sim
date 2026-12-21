"""Synthetic checks for finite policy ceilings and the independence of the map."""

import unittest

import events_servegen_v11 as events
import numpy as np
import report_servegen_v11 as r


def fixture():
    records = []
    histories = {}
    rng = np.random.default_rng(56)
    for i in range(9):
        histories[i] = dict.fromkeys(r.history.FEATURES, float(i + 1))
        histories[i]["gamma"] = 10.0
        for load in r.study.cal.LOADS:
            for d in (0, 1):
                for m in r.MENU:
                    records.append(
                        dict(
                            profile=i,
                            load=load,
                            draw=d,
                            policy=m,
                            split="teacher" if i < 6 else "validation",
                            reward=float(rng.normal()),
                            **{k: float(1 + rng.random()) for k in r.METRICS},
                        )
                    )
    return records, histories


class MapTests(unittest.TestCase):
    def test_monotonicity_and_budget(self):
        rows, features = fixture()
        tables = r.evaluate(rows, features)
        result = {a["rule"]: a for a in tables["effects"] if a["load"] == "all"}
        values = [
            result[m]["reward"]
            for m in (
                "best_fixed",
                "best_load",
                "best_gamma",
                "best_profile",
                "best_draw",
            )
        ]
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[1], values[2])
        for name in ("phase_fixed", "vary_p", "vary_d"):
            self.assertLessEqual(
                result[name]["reward"], result["vary_both"]["reward"] + r.TOL
            )
        self.assertLessEqual(result["vary_both"]["reward"], values[-2] + r.TOL)
        for name in ("tail_3", "shape_3", "shape_iat_3", "train_load"):
            self.assertLessEqual(result[name]["reward"], values[-2] + r.TOL)
        for name in ("safe_profile", "safe_draw"):
            self.assertEqual(result[name]["violations"], 0)
            self.assertLessEqual(result[name]["e2e_mean_s_pct"], 1e-10)
        self.assertLessEqual(
            result["safe_draw"]["e2e_mean_s_pct"],
            result["safe_profile"]["e2e_mean_s_pct"] + 1e-10,
        )

    def test_validate_labels_never_feed_train(self):
        rows, features = fixture()
        a = r.evaluate(rows, features)["choices"]
        for row in rows:
            if row["split"] == "validation":
                row["reward"] *= -5
        b = r.evaluate(rows, features)["choices"]
        for x, y in zip(a, b, strict=True):
            for k in x:
                if k.startswith(("train", "tail", "means", "shape")):
                    self.assertEqual(x[k], y[k])

    def test_reject_incomplete_pairs(self):
        rows, _ = fixture()
        with self.assertRaises(ValueError):
            r.panel(rows[1:])
        with self.assertRaises(ValueError):
            r.panel(rows + rows[:1])

    def test_replicate_diagnostics_use_only_opposite_draw(self):
        rows, features = fixture()
        for row in rows:
            row["reward"] = float(row["policy"] == ("AA" if row["draw"] else "SS"))
        plans = r.hindsight(r.panel(rows), features)
        for (_, _, d), action in plans["other_vary_both"].items():
            self.assertEqual(action, "SS" if d else "AA")
        self.assertTrue(set(plans["other_vary_d"].values()) <= {"SA", "SS"})
        self.assertTrue(set(plans["other_vary_p"].values()) <= {"AS", "SS"})
        for k in ("other_fixed", "other_load", "other_gamma", "other_profile"):
            for (_, _, d), action in plans[k].items():
                self.assertEqual(action, "SS" if d else "AA")

    def test_policy_interaction(self):
        flip = r.interaction({"AA": 0, "AS": 0, "SA": 0.2, "SS": -0.1})
        self.assertAlmostEqual(flip["value_d_known"], 0.05)
        self.assertEqual(flip["reversal"], 1)
        self.assertAlmostEqual(flip["interaction"], -0.3)
        no_flip = r.interaction({"AA": 0, "AS": 0, "SA": 0.2, "SS": 0.1})
        self.assertAlmostEqual(no_flip["value_d_known"], 0.0)

    def test_stopping_uses_first_eligible_event(self):
        prefix = [{"pressure": [0.5, 0.25, 0, 0]}, {"pressure": [0.75, 0, 0.25, 0]}]
        self.assertEqual(
            events.triggers(prefix),
            {"first": 0, "pressure": 1, "clear": 0, "blocked": -1},
        )
        blocked = [{"pressure": [1, 0, 0, 1]}]
        self.assertEqual(
            events.triggers(prefix + blocked * 2),
            {"first": 0, "pressure": 1, "clear": 0, "blocked": 2},
        )
        self.assertEqual(set(events.triggers([]).values()), {-1})

    def test_distinguish_tie_and_unstable_winner(self):
        rows, _ = fixture()
        for row in rows:
            row["reward"] = float(row["policy"] == ("AS" if row["draw"] else "SA"))
        groups = r.panel(rows)
        self.assertEqual(r.stability(groups, 0, "low")["common_winner"], 0)
        groups[0, "low", 0]["AS"]["reward"] = 1.0
        self.assertEqual(r.stability(groups, 0, "low")["common_winner"], 1)

    def test_clipped_same_gamma_different_other_features(self):
        rows, features = fixture()
        train = r.panel([p for p in rows if p["split"] == "teacher"])
        targets = [(i, "high", 0) for i in (6, 7, 8)]
        plans = r.selectors(train, targets, features)
        self.assertEqual(len(set(plans["tail_3"].values())), 1)
        with self.assertRaises(ValueError):
            r.selectors(train, [(3, "low", 1)], features)

    def test_warm_control_is_scoped(self):
        table = r.history.rr.grid.ARCHETYPES
        original = dict(table)
        with r.history.warm_specs({"example": {"gamma": 1.1}}) as spec:
            self.assertEqual(table[spec["example"]["archetype"]]["gamma_initial"], 1.1)
        self.assertEqual(table, original)


if __name__ == "__main__":
    unittest.main()
