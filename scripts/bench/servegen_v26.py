"""Long/short ServeGen cohorts and paired single-decision interventions."""

import json
from types import SimpleNamespace

import servegen_v25 as parent

sim = parent.prev
ROOT = parent.ROOT.with_name("servegen_v26")
pin = parent.pin
write = parent.write
STEPS = 4


def grid(step, workers=6):
    if step < 0:
        return sim.grid(-1, workers)
    a = SimpleNamespace(
        root=ROOT / f"round{step}", source=sim.old.exp.cal.ROOT, workers=workers
    )
    data = sim.old.cases(3000 + step, clients=(53, 129, 31, 58))

    extra = sim.old.cases(3100 + step, clients=(53,))[53]["rows"]
    for c, w in data.items():
        rows = w["rows"]
        for i in range(32, 56):
            rows[i]["arrival_s"] = rows[32 + (i - 32) // 8 * 8]["arrival_s"]
        if c in (53, 129):
            w["context_seed"] = extra[0]["request_id"]
            for i, r in enumerate(rows):
                if c == 53 and i % 4 != 0:
                    r["input_tokens"] += extra[i]["input_tokens"]
                elif c == 129 and i % 3 == 1:
                    r["input_tokens"] = (
                        extra[i]["input_tokens"]
                        + extra[(i + 1) % len(extra)]["input_tokens"]
                    )
                if r["input_tokens"] > 4096:
                    raise ValueError("prompt too long")
    pin(a.root / "inputs.json", data)
    return a, data


def run(step, models, workers=8):
    a, data = grid(step, workers)
    jobs = []
    for name, model in models.items():
        if model:
            pin(a.root / name / "actor.json", model)
        for c, w in data.items():
            if name == "pairP" and c not in (53, 129):
                continue
            if name == "pairD" and c == 53:
                continue
            jobs.append((c, dict(w, explore=step >= 0), name))
    sim.old.launch(a, jobs, sim.stream, min_updates=2)
    return a, data


def start():
    return json.loads((parent.ROOT / "round3/updated.json").read_text())


if __name__ == "__main__":
    for step in range(STEPS):
        run(step, {"UB": None})
