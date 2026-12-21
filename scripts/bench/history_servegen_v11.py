"""Independent completed histories and a tail-informed UniBoost control."""

import sys
from contextlib import contextmanager

import numpy as np
import servegen_v11 as study

WARM = "warm"
MENU = (*study.MENU, WARM)
FEATURES = (
    "gamma",
    "mean_p",
    "mean_d",
    "cv_p",
    "cv_d",
    "median_p_ratio",
    "median_d_ratio",
    "p90_p_ratio",
    "p90_d_ratio",
    "short_d",
    "iat_cv",
)
rr = study.PHASE.rr


def profile(meta):
    from servegen import construct

    w, _ = study.sg.window(meta["model"], meta["client"], meta["timestamp"])
    seed = meta["seed"] + 2000000
    rng = np.random.RandomState(seed)
    data = construct._sample_data_batch(w, 512, rng)
    gaps = construct._sample_iats(w, 512 / w.window_size, rng)
    p, d = (
        np.array([x[k] for x in data], float) for k in ("input_tokens", "output_tokens")
    )
    low, high = np.quantile((p + d) / 250, [0.95, 0.99])
    gamma = float(np.clip(np.log(5) / max(high - low, 1e-9), 1e-5, 10))
    vals = [
        gamma,
        p.mean(),
        d.mean(),
        p.std() / p.mean(),
        d.std() / d.mean(),
        np.median(p) / p.mean(),
        np.median(d) / d.mean(),
        np.quantile(p, 0.9) / p.mean(),
        np.quantile(d, 0.9) / d.mean(),
        np.mean(d <= 16),
        gaps.std() / gaps.mean(),
    ]
    return {"history_seed": seed, **dict(zip(FEATURES, map(float, vals), strict=True))}


def profiles(a, windows):
    sys.path.insert(0, str(study.sg.SERVEGEN))
    result = {
        ds: profile(w) for split in study.SPLITS for ds, w in windows[split, 0].items()
    }
    study.cal.pin(a.root / "profiles.json", result)
    return result


@contextmanager
def warm_specs(features):
    # The CLI grid builds policy configs from a named archetype. Register
    # disjoint names only while this synchronous stage is active.
    table = rr.grid.ARCHETYPES
    additions = {
        f"v11_{ds}": {**table["uniboost"], "gamma_initial": v["gamma"]}
        for ds, v in features.items()
    }
    if table.keys() & additions.keys():
        raise ValueError("overlapping control")
    table.update(additions)
    try:
        yield {ds: rr.grid._policy_spec(f"v11_{ds}", {}) for ds in features}
    finally:
        for key in additions:
            del table[key]


def run(a):
    windows = study.prepare(a)
    features = profiles(a, windows)
    with warm_specs(features) as specs:
        for draw in (0, 1):
            blocks = {
                ds: b
                for split in study.SPLITS
                for ds, b in study.cal.blocks(windows[split, draw]).items()
            }

            def provider(ds, level, start, blocks=blocks):
                return blocks[ds]["rows"], 1.0, None, blocks[ds]["scale"]

            def configure(name, param, prior, ds, rows, start, scenario, blocks=blocks):
                return specs[blocks[ds]["dataset"]]

            study.PHASE.run_stage(
                a.root,
                f"warm_{draw}",
                {WARM: None},
                a.workers,
                contexts=[
                    (ds, study.sim.PD, 1, b["load"], 0) for ds, b in blocks.items()
                ],
                configure=configure,
                data_provider=provider,
            )


if __name__ == "__main__":
    run(study.options())
