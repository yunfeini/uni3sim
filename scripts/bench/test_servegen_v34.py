from types import SimpleNamespace

from train_servegen_v34 import adapt

from src.serving.schedule.policy.set_actor import admission_limit


def test_kl_control():
    assert adapt(4, 0.001) == 4
    assert adapt(4, 0.002) == 8
    assert adapt(4, 0) == 2
    assert adapt(0.25, 0) == 0.25
    assert adapt(64, 0.002) == 64


def test_cooldown_and_forward_progress():
    a = SimpleNamespace(skips={})
    q = [SimpleNamespace(request_id=i, arrival_time_s=0.0) for i in range(4)]
    busy = [0.5, 0.25, 0.25, 0]
    assert admission_limit(a, [0.25, 0, 0, 0], q, 0.05, 4) == 4
    assert admission_limit(a, busy, q, 0.05, 4) == 2
    assert admission_limit(a, busy, q, 0.06, 4) == 4
    assert admission_limit(a, busy, q, 0.25, 4) == 4
    a.skips[0] = 1
    assert admission_limit(a, busy, q, 0.1, 4) == 4
    assert admission_limit(a, busy, q[:1], 0.1, 2) == 2
