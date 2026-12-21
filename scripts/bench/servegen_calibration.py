"""Client-disjoint ServeGen splits, sequential validation and selection on dev only."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import servegen_data as sg

sys.path.append(str(sg.HERE / "src/serving/schedule/policy"))
from phase_gate import LocalResidual, ResidualEstimator, crps

ROOT = sg.ROOT.with_name("servegen_v5")
MANIFEST = Path(__file__).with_name("servegen_windows_v5.json")
# Two short-output windows per size class. All 15 clients enter the distribution audit.
NATIVE_VALIDATION = frozenset({39, 22, 59, 35, 103, 141})
LOADS = {"low": 1.0, "high": 3.0}
OPTIONS = {
    "frozen": None,
    **{
        f"h{h}_s{s}": {"bandwidth": h, "strength": s}
        for h in (0.1, 0.5, 2.0)
        for s in (0.25, 2.0)
    },
}


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pin(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"{path.name} changed, use a fresh directory")
    if not path.exists():
        path.write_bytes(raw)


def manifest():
    """Entries are (language model size, client, 600 s window start, seed)."""
    splits = json.loads(MANIFEST.read_text())
    if not NATIVE_VALIDATION.issubset(c for _, c, _, _ in splits["validation"]):
        raise ValueError("missing native validation client")
    clients = {c for group in sg.WINDOWS.values() for _, c, _ in group}
    seeds = set()
    for windows in splits.values():
        for _, c, _, seed in windows:
            if c in clients or seed in seeds:
                raise ValueError("client or seed overlap")
            clients.add(c)
            seeds.add(seed)
    return splits


def generate(stage):
    return generate_windows(stage, manifest()[stage])


def generate_windows(stage, entries):
    sys.path.insert(0, str(sg.SERVEGEN))
    from servegen import construct

    sampler = Path(construct.__file__).resolve()
    if sampler != (sg.SERVEGEN / "servegen/construct.py").resolve():
        raise ValueError("unexpected ServeGen")
    windows = {}
    for model, c, ts, seed in entries:
        w, meta = sg.window(model, c, ts)
        ds = f"sg_{model}_{c}_{ts}"
        rng = np.random.RandomState(seed)
        n = {"prior": 20, "teacher": 24, "online": 24}.get(stage, 48)
        lengths = construct._sample_data_batch(w, n, rng)
        mean_in, mean_out = [
            float(np.arange(len(p)) @ p)
            for p in (w.dataset["input_tokens"], w.dataset["output_tokens"])
        ]
        if stage in ("teacher", "online", "validation"):
            gaps = construct._sample_iats(w, w.rate, rng)
            if len(gaps) < 24 or not np.isfinite(gaps).all() or min(gaps) < 0:
                raise ValueError("invalid ServeGen gaps")
            times = np.cumsum(gaps[:24])
            meta["times"] = (times - times[0]).tolist()
        pairs = [[int(r["input_tokens"]), int(r["output_tokens"])] for r in lengths]
        if any(min(x, y) <= 0 or x + y > 8192 for x, y in pairs):
            raise ValueError("invalid length")
        windows[ds] = dict(
            **meta,
            stage=stage,
            seed=seed,
            pairs=pairs,
            mean_in=mean_in,
            mean_out=mean_out,
            simulate=stage in ("teacher", "online")
            or (stage == "validation" and c in NATIVE_VALIDATION),
        )
    return {"windows": windows, "sampler": sg.sha(sampler)}


def prepare(root, stage):
    data = generate(stage)
    pin(root / f"{stage}_data.json", data)
    return data["windows"]


def blocks(windows):
    result = {}
    for ds, w in windows.items():
        if not w["simulate"]:
            continue
        for level, intensity in LOADS.items():
            name = f"{ds}_{level}"
            rows = [
                {
                    "request_id": f"{ds}:{i:03d}",
                    "arrival_s": t,
                    "input_tokens": x,
                    "output_tokens": y,
                }
                for i, (t, (x, y)) in enumerate(zip(w["times"], w["pairs"]))
            ]
            result[name] = {
                "dataset": ds,
                "load": level,
                "rows": rows,
                "scale": 30000 * intensity / w["mean_in"] / w["rate"],
            }
    return result


def score(prior, pairs, option, *, rolling=False):
    # All forecasts for one request precede its completion update.
    model = LocalResidual(prior, **option) if option else ResidualEstimator(prior)
    measures = defaultdict(list)
    for x, y in pairs:
        for a in (0, 1, 16, 64):
            if y <= a:
                continue
            pred, _ = model.predict(x, a)
            v, p = model.distribution(x, a)
            if not np.isclose(pred, v @ p):
                raise ValueError("inconsistent distribution")
            t = y - a
            measures[a].append(
                (crps(v, p, t), abs(t - pred), pred - t, float(p[v < t].sum() < 0.9))
            )
        if option or rolling:
            model.observe(x, y)
    for a, values in measures.items():
        loss, mae, bias, coverage = np.mean(values, axis=0)
        yield {
            "attained": a,
            "n": len(values),
            "crps": loss,
            "mae": mae,
            "bias": bias,
            "coverage90": coverage,
        }


def evaluate(prior, windows, names):
    rows = []
    for ds, w in windows.items():
        x, y = zip(*w["pairs"])
        for mode, output in (
            ("native", y),
            ("permuted", np.random.default_rng(w["seed"] + 100000).permutation(y)),
        ):
            pairs = list(zip(x, output))
            for name in names:
                for r in score(
                    prior,
                    pairs,
                    None if name == "rolling" else OPTIONS[name],
                    rolling=name == "rolling",
                ):
                    rows.append({"dataset": ds, "mode": mode, "method": name, **r})
    return rows


def select(root):
    prior = [p for w in prepare(root, "prior").values() for p in w["pairs"]]
    if len(prior) > 512:
        raise ValueError("prior exceeds estimator history")
    pin(root / "prior.json", prior)
    rows = evaluate(prior, prepare(root, "dev"), OPTIONS)
    write(root / "dev_scores.csv", rows)
    losses = {
        k: mean(r["crps"] for r in rows if r["attained"] == 1 and r["method"] == k)
        for k in OPTIONS
    }
    winner = min(losses, key=losses.get)
    pin(
        root / "selection.json",
        {
            "dev": losses,
            "winner": winner,
            "kernel": OPTIONS[winner],
            "hashes": {
                file: sg.sha(root / file)
                for file in ["prior.json", "prior_data.json", "dev_data.json"]
            },
        },
    )
    print(losses, winner, flush=True)


def selection(root):
    data = json.loads((root / "selection.json").read_text())
    if (
        any(sg.sha(root / f) != h for f, h in data["hashes"].items())
        or OPTIONS[data["winner"]] != data["kernel"]
    ):
        raise ValueError("altered calibration")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    select(p.parse_args().root)
