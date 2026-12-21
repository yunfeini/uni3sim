"""Factorial ServeGen teachers and compact dual actors."""

from types import SimpleNamespace

import servegen_v26 as prev

from src.serving.schedule.policy import context_rank as rank

sim = prev.sim
ROOT = prev.ROOT.with_name("servegen_v27")
pin, write = prev.pin, prev.write
ROLES = sim.ROLES
MENU = ("AA", "AS", "SA", "SS")


def head(role, short):
    weights = [0.0] * (rank.ACTIONS * rank.CONTEXT)
    weights[0 if short else 2 * rank.CONTEXT] = 1.0
    m = {
        "kind": "neural_rank",
        "role": role,
        "context_rank": weights,
        "residual": [0.0, 0.0, 0.0],
    }
    if role == "prefill":
        m["budget"] = 8192
    return m


def teacher(name):
    return {
        "kind": "dual_rank",
        **{r: head(r, letter == "S") for r, letter in zip(ROLES, name, strict=True)},
    }


def grid(workers=10):
    a = SimpleNamespace(
        root=ROOT / "teacher", source=sim.old.exp.cal.ROOT, workers=workers
    )
    data = sim.old.cases(4000, clients=(7, 119, 31, 58, 53, 129))
    extra = sim.old.cases(4100, clients=(53,))[53]["rows"]
    for c, w in data.items():
        rows = w["rows"]
        for i, r in enumerate(rows):
            if i >= 32:
                r["arrival_s"] = rows[32 + (i - 32) // 8 * 8]["arrival_s"]
            if c == 53 and i % 4 != 0:
                r["input_tokens"] += extra[i]["input_tokens"]
            elif c == 129 and i % 3 == 1:
                r["input_tokens"] = (
                    extra[i]["input_tokens"] + extra[(i + 1) % 56]["input_tokens"]
                )
            if r["input_tokens"] > 4096:
                raise ValueError("oversize prompt")
    pin(a.root / "inputs.json", data)
    return a, data


def launch(a, data, models, explore=False):
    jobs = []
    for name, model in models.items():
        if model:
            pin(a.root / name / "actor.json", model)
        jobs.extend((c, dict(w, explore=explore), name) for c, w in data.items())
    sim.old.launch(a, jobs, sim.stream, min_updates=2)


if __name__ == "__main__":
    launch(*grid(), {"UB": None, **{m: teacher(m) for m in MENU}})
