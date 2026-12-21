"""Reproducible language-client windows from the sibling ServeGen checkout."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
SERVEGEN = HERE.parent / "ServeGen"
ROOT = HERE / "experiment_logs/serving/policy_bench/servegen_v4"
# (model, client, 600-second timestamp). Sources are disjoint by model and client.
WINDOWS = {
    "prior": (("m-small", 23, 610200), ("m-mid", 37, 69000), ("m-large", 154, 66000)),
    "teacher": (
        ("m-small", 33, 165000),
        ("m-mid", 24, 1073400),
        ("m-large", 81, 482400),
    ),
    "online": (("m-small", 0, 143400), ("m-mid", 106, 63600), ("m-large", 27, 308400)),
}
SEEDS = {"prior": 3700, "teacher": 4700, "online": 5700}
INTENSITIES = (1.5, 2.0, 3.0)


def require_training_source(dataset):
    if not str(dataset).lower().startswith(("sg_", "servegen")):
        raise ValueError(
            "BurstGPT and Azure are test-only. Use the ServeGen training "
            "pipeline in scripts/bench/reproduce_servegen.sh"
        )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(stage, i):
    model, client, ts = WINDOWS[stage][i]
    return f"sg_{model}_{client}_{ts}"


def window(model, client, ts):
    from servegen.workload_types import ClientWindow

    stem = SERVEGEN / "data/language" / model / f"chunk-{client}"
    trace, data = (
        Path(str(stem) + suffix) for suffix in ("-trace.csv", "-dataset.json")
    )
    with trace.open() as stream:
        _, rate, cv, kind, shape, scale = next(
            r for r in csv.reader(stream) if int(r[0]) == ts
        )
    anchor = ts // 21600 * 21600
    params = json.loads(data.read_text())[str(anchor)]
    pdf = {}
    for name in ("input_tokens", "output_tokens"):
        pmf = ast.literal_eval(params[name])
        if not pmf or min(pmf) <= 0 or max(pmf) > 4096:
            raise ValueError("unsupported language length support")
        values = np.array([pmf.get(k, 0.0) for k in range(max(pmf) + 1)])
        if not np.isfinite(values).all() or values.min() < 0 or values.sum() <= 0:
            raise ValueError("invalid token mass")
        pdf[name] = (values / values.sum()).tolist()
    if (
        kind not in ("Weibull", "Gamma")
        or min(float(shape), float(scale), float(rate)) <= 0
    ):
        raise ValueError("invalid arrival parameters")
    w = ClientWindow(
        client,
        ts,
        600,
        float(rate),
        float(cv),
        (kind, (float(shape), float(scale))),
        pdf,
    )
    meta = {
        "model": model,
        "client": client,
        "timestamp": ts,
        "pmf_timestamp": anchor,
        "rate": w.rate,
        "cv": w.cv,
        "arrival": w.arrival_pat,
        "trace_sha": sha(trace),
        "pmf_sha": sha(data),
    }
    return w, meta


def build():
    # Use the original batch sampler, including its shared input/output quantiles.
    if str(SERVEGEN) not in sys.path:
        sys.path.insert(0, str(SERVEGEN))
    from servegen import construct

    if (
        Path(construct.__file__).resolve()
        != (SERVEGEN / "servegen/construct.py").resolve()
    ):
        raise ValueError("unexpected ServeGen sampler")
    seen, result = (
        set(),
        {"sampler_sha": sha(Path(construct.__file__)), "prior": [], "windows": {}},
    )
    for stage, group in WINDOWS.items():
        for i, key in enumerate(group):
            if key[:2] in seen:
                raise ValueError("client overlap")
            seen.add(key[:2])
            w, meta = window(*key)
            name, seed = identity(stage, i), SEEDS[stage] + i
            rng = np.random.RandomState(seed)
            n = 48 if stage == "prior" else 24
            lengths = [
                (int(r["input_tokens"]), int(r["output_tokens"]))
                for r in construct._sample_data_batch(w, n, rng)
            ]
            if any(min(x, y) <= 0 or x + y > 8192 for x, y in lengths):
                raise ValueError("invalid sampled lengths")
            meta.update(stage=stage, seed=seed, count=n)
            result["windows"][name] = meta
            if stage == "prior":
                result["prior"].extend(lengths)
                continue
            gaps = construct._sample_iats(w, w.rate, rng)
            if len(gaps) < n or not np.isfinite(gaps).all() or min(gaps) < 0:
                raise ValueError("invalid interarrival samples")
            mean_in = (
                np.arange(len(w.dataset["input_tokens"])) @ w.dataset["input_tokens"]
            )
            target = INTENSITIES[i] * 30000 / mean_in
            times = np.cumsum(gaps[:n])
            meta.update(
                target_rate=float(target),
                scale=float(target / w.rate),
                intensity=INTENSITIES[i],
                rows=[
                    {
                        "request_id": f"{name}:{j:03d}",
                        "arrival_s": float(t - times[0]),
                        "input_tokens": x,
                        "output_tokens": y,
                    }
                    for j, (t, (x, y)) in enumerate(zip(times, lengths))
                ],
            )
    return result


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    data = build()
    for name, obj in (("servegen.json", data), ("prior.json", data["prior"])):
        path = root / name
        raw = json.dumps(obj, indent=2, sort_keys=True).encode()
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(
                "ServeGen source or seeds changed, use a new result directory"
            )
        if not path.exists():
            path.write_bytes(raw)
    return data
