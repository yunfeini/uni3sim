"""Paired controls for fresh training seeds."""

from concurrent.futures import ThreadPoolExecutor

import servegen_v29 as study


def control(step):
    a, data = study.sim.prev.grid(step, workers=4)
    study.sim.launch(a, data, {"UB": None})


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(control, (4, 5, 6)))
