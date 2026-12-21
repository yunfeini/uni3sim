import numpy as np
import pytest
import servegen_v31 as run

from src.serving.schedule.policy import neural_rank


def test_zero_window_teacher_requires_explicit_training_probe():
    x = np.zeros((4, 28))
    x[:, 1] = [0.7, 0.6, 0.2, 0.3]
    model = run.sim.study.head("decode", True)
    cfg = {"model": model}
    assert neural_rank.decision(x, 1, cfg, None)["selected"] == [2]
    with pytest.raises(ValueError):
        neural_rank.decision(x, 1, cfg, None, forced=True)
    model["control_window"] = 0
    with pytest.raises(ValueError):
        neural_rank.decision(x, 1, cfg, None, forced=True)
    model["teacher_probe"] = True
    assert neural_rank.decision(x, 1, cfg, None, forced=True)["selected"] == [0]
