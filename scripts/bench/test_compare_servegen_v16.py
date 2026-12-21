"""Drained period and matched comparison tests."""

from types import SimpleNamespace as Obj

import pytest
import report_compare_servegen_v16 as report

from evaluation.serving.simulation.period_summary import summarize


def periods():
    reqs = [
        Obj(request_id=i, arrival_time_s=t, output_tokens=y)
        for i, (t, y) in enumerate([(0, 3), (10, 1), (10.2, 2), (20, 2)])
    ]
    metrics = {
        i: Obj(latency_s=d, ttft_s=0.1, tpot_s=p)
        for i, (d, p) in enumerate([(7, 3), (0.1, None), (0.5, 0.4), (1, 0.9)])
    }
    return (
        reqs,
        metrics,
        {"seconds": 10, "size": [1, 2, 1], "groups": ["warm", "test", "test"]},
    )


def test_pooled_latency_and_active_tps():
    s = summarize(*periods())["test"]
    assert s["n"] == 3
    assert s["e2e"] == pytest.approx(1.6 / 3)
    assert s["p99"] == pytest.approx(0.99)
    assert s["tpot"] == pytest.approx(0.65)
    assert s["out_tps"] == pytest.approx(5 / 1.7)


def test_period_validation():
    reqs, metrics, spec = periods()
    with pytest.raises(ValueError, match="incomplete"):
        summarize(reqs, metrics, dict(spec, size=1))
    metrics[2].latency_s = 9.9
    with pytest.raises(ValueError, match="undrained"):
        summarize(reqs, metrics, spec)


def matches():
    return [
        {
            "suite": "Warm",
            "source": "azure_full",
            "load": load,
            "queues": 1,
            "slice": 1500,
            "scenario": report.PD,
            "method": m,
            "scale": 1,
            "n": 24,
            "e2e_ms": e,
            "p99_ms": p,
            "out_tps": t,
            "ttft_ms": 1,
            "tpot_ms": 1,
            "reward": r,
        }
        for load, m, e, p, t, r in [
            ("low", "UniBoost", 10, 100, 100, 1),
            ("low", "V16-PG", 9, 101, 99, 1),
            ("high", "UniBoost", 100, 200, 100, 1),
            ("high", "V16-PG", 120, 200, 98, 2),
        ]
    ]


def test_equal_weight_ratios_and_risk():
    pairs = report.pair_rows(matches())
    total = next(r for r in report.aggregate(pairs, True) if r["group"] == "all")
    assert total["e2e_ms_pct"] == pytest.approx(5)
    assert total["breaches"] == 1
    assert (total["wins"], total["ties"], total["losses"]) == (1, 1, 0)


def test_reject_unpaired_or_duplicate_methods():
    rows = matches()
    with pytest.raises(ValueError, match="duplicate"):
        report.pair_rows(rows + [rows[0]])
    with pytest.raises(ValueError, match="unpaired"):
        report.pair_rows(rows[1:])
