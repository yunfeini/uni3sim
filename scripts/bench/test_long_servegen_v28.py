import pytest
import report_long_servegen_v28 as r


def test_partial_idle_and_tail():
    paths = [
        dict(
            arrival=a,
            finish=b,
            e2e=b - a,
            ttft=b - a,
            tpot=None,
            input_tokens=8,
            output_tokens=1,
            handed_off=False,
            **{k: (b - a if k == "p_run" else 0) for k in r.STAGES},
        )
        for a, b in [(0, 1), (0.5, 2), (4, 7)]
    ]
    d = r.metrics(paths)
    assert d["busy_s"] == 5 and d["wall_s"] == 7
    assert d["tpot_n"] == 0 and d["tpot_mean_ms"] is None
    assert d["p_run_at_p99_ms"] == pytest.approx(d["e2e_p99_ms"])
    assert d["out_tps"] == pytest.approx(0.6)


def test_replay_gamma():
    paths = [
        {"input_tokens": i, "output_tokens": 2, "p_end": i / 100} for i in (10, 20)
    ]
    rec = {"samples": 2, "gamma_samples": 2, "gamma": 10.0}
    r.verify_gamma(paths, "prefill", [rec])
    with pytest.raises(AssertionError):
        r.verify_gamma(paths, "prefill", [dict(rec, gamma=0.1)])


def test_stream_preserves_arrivals():
    rows = [{"request_id": i, "arrival_s": i * 0.25} for i in range(544)]
    data = r.run.workload(rows, 2.0)
    assert len(data) == 288
    assert data[24]["arrival_s"] == 10 and data[25]["arrival_s"] == 10.125


def test_v25_carry_over(monkeypatch):
    paths = [
        {"request_id": k, "input_tokens": n, "p_start": t}
        for k, n, t in [("running", 6, 0), ("a", 6, 1), ("b", 2, 2)]
    ]
    steps = [
        {"step_id": "prefill-0:vllm", "start_time_s": i, "scheduled_tokens": n}
        for i, n in enumerate([3, 8, 3])
    ]
    raw = {
        "scheduler_progress": {"series": steps},
        "scheduler_runtime": {"prefill-0": {"max_num_batched_tokens": 8}},
    }
    cfg = {"model": {"budget": 8}}
    e = {
        "candidates": ["a", "b"],
        "dispatch": ["running", "a"],
        "x": [],
        "free": 2,
        "selected": [0, 1],
        "action": 0,
        "t": 1,
    }
    monkeypatch.setattr(
        r.neural_rank, "decision", lambda *args: {"selected": [0, 1], "action": 0}
    )
    assert r.check_prefill([e], paths, raw, cfg) == (0, 1)
    with pytest.raises(ValueError, match="actual prefix"):
        r.check_prefill([dict(e, dispatch=["running", "a", "b"])], paths, raw, cfg)
