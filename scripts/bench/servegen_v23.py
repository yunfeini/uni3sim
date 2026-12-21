"""V23 native PD rollout grid. Train only on fresh ServeGen streams."""

import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
import servegen_v22 as prev
import train_servegen_v22 as upper

exp, audit = prev.exp, prev.old.audit
launch = prev.sim.run.old.study.previous.prev.v15.launch
ROOT = prev.root.with_name("servegen_v23")
TRAIN = ((7, 129), (31, 58), (7, 58))
VALID = (11, 158, 13, 29)
N = 24
PREFIX = 8
RATES = (600, 1050)


def cases(step, *, clients=None):
    train = step >= 0
    ids = clients if clients is not None else (TRAIN[step] if train else VALID)
    entries = {c: (k, m, t) for k, g in exp.entries().items() for m, c, t in g}
    entries.update({c: ("validation", m, t) for m, c, t in prev.UNSEEN})
    sys.path.insert(0, str(exp.sg.SERVEGEN))
    from servegen import construct

    result = {}
    for c in ids:
        split, model, ts = entries[c]
        if split != ("teacher" if train else "validation"):
            raise ValueError("invalid ServeGen split")
        src, meta = exp.sg.window(model, c, ts)
        mean = (
            np.arange(len(src.dataset["output_tokens"])) @ src.dataset["output_tokens"]
        )
        seed = 23000000 + (step + 1) * 1000 + c
        rng = np.random.RandomState(seed)
        rows = []
        for j, count in enumerate((PREFIX, N, N)):
            pairs = construct._sample_data_batch(src, count, rng)
            times = np.cumsum(construct._sample_iats(src, count / src.window_size, rng))
            times = (
                (times - times[0])
                * count
                / src.window_size
                * mean
                / (750 if not j else RATES[j - 1])
            )
            if times[-1] >= 10:
                raise ValueError("cohort overlap")
            for i, (pair, t) in enumerate(zip(pairs, times, strict=True)):
                rows.append(
                    {
                        "request_id": f"sg23_{seed}_{j}_{i}",
                        "arrival_s": round(float(j * 10 + t), 6),
                        "input_tokens": int(pair["input_tokens"]),
                        "output_tokens": int(pair["output_tokens"]),
                    }
                )
        result[c] = dict(
            **meta, seed=seed, mean_y=mean, rows=rows, profile=upper.shared()
        )
    return result


def grid(step, workers):
    root = ROOT / ("validation" if step < 0 else f"round{step}")
    a = SimpleNamespace(root=root, source=exp.cal.ROOT, workers=workers)
    data = cases(step)
    exp.cal.pin(root / "inputs.json", data)
    return a, data


def stream(a, c, w, m):
    if m in ("UB", "Roll", "V22b"):
        return prev.stream(a, c, w, m)
    ds, rows, spec = prev.sim.stream(a, c, w, "renew")
    model = json.loads((a.root / m / "actor.json").read_text())
    if model["kind"] != "neural_rank":
        raise ValueError("expected direct neural ranker")
    cfg = {"model": model, "profile": upper.shared(), "handoff": "renew"}
    if w.get("explore"):
        cfg["sample_seed"] = w["seed"] + 700000
    spec["phase_gate"]["decode_event"] = cfg
    return ds, rows, spec


def baseline(workers):
    for step in range(len(TRAIN)):
        a, data = grid(step, workers)
        launch(a, [(c, w, "UB") for c, w in data.items()], stream, min_updates=2)
    a, data = grid(-1, workers)
    launch(
        a,
        [(c, w, m) for c, w in data.items() for m in ("UB", "Roll", "V22b")],
        stream,
        min_updates=2,
    )


def read(a, c, w, m, explore=False):
    ds, rows, spec = stream(a, c, dict(w, explore=explore), m)
    (paths,), pools, digest = audit.read(a.root / m, ds, m, rows, spec, continuous=True)
    groups = [paths[:PREFIX], paths[PREFIX : PREFIX + N], paths[PREFIX + N :]]
    for i, g in enumerate(groups):
        if g[0]["arrival"] != i * 10 or max(p["finish"] for p in g) >= (i + 1) * 10:
            raise ValueError("episode boundary")
    for role, pool in pools.items():
        records = pool["window_records"]
        if len(records) != 2:
            raise ValueError("missing dynamic gamma")
        audit.check_updates(groups, role, "UB", records)
    events = [[], [], []]
    if m != "UB":
        gate = pools["decode-0"]["phase_gate"]
        cfg = spec["phase_gate"]["decode_event"]
        if m in ("Roll", "V22b"):
            prev.fit.table.events(gate, cfg)
        for e in gate["trajectory"]:
            j = e["window"]
            if m not in ("Roll", "V22b"):
                snap = prev.fit.snapshot(groups[j], e["t"])
                if any(abs(e["kv"][k] - val) > 1e-8 for k, val in snap.items()):
                    raise ValueError("inconsistent handoff snapshot")
            events[j].append(e)
    return groups, events, digest


def paired(a, c, w, m, explore=False):
    groups, events, sig = read(a, c, w, m, explore)
    controls, _, ref = read(a, c, w, "UB")
    if sig != ref:
        raise ValueError("different request streams")
    for j, (g, base, trajectory) in enumerate(
        zip(groups, controls, events, strict=True)
    ):
        score = audit.score([g])
        delta = prev.fit.table.difference(score, audit.score([base]))
        yield (
            dict(
                client=c,
                method=m,
                window=j,
                events=len(trajectory),
                changes=sum(e["action"] for e in trajectory),
                **score,
                **delta,
            ),
            trajectory,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    baseline(parser.parse_args().workers)
