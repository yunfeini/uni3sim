"""Train on synthetic ServeGen events and evaluate only on fixed external traces."""

import argparse
import json
from pathlib import Path

import run_phase_study as phase
import servegen_data as sg

TEST_START = 1000
ROLES = ("pd_disagg", "colocated")
FLIPS = (-1, 0, 2, 4)
TEST_METHODS = {
    "reference": ("v19", "uniboost", "phase"),
    "actors": ("sg_bc", "sg_ppo"),
}
FROZEN_FILES = (
    "servegen.json",
    "prior.json",
    "teacher_map.json",
    "online_events.json",
    "sg_bc.npz",
    "sg_ppo.npz",
)


def freeze(root):
    manifest = {
        "weights_and_data": {f: sg.sha(root / f) for f in FROZEN_FILES},
        "test_sources": list(phase.SOURCES),
        "test_start": TEST_START,
        "block": phase.BLOCK,
        "methods": {k: list(v) for k, v in TEST_METHODS.items()},
    }
    path = root / "frozen.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("frozen protocol changed, use a fresh result directory")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2))


def verify_frozen(root):
    if not (root / "frozen.json").is_file():
        raise ValueError("fit ServeGen BC and PPO before external evaluation")
    freeze(root)


def external_block(dataset, start):
    if dataset not in phase.SOURCES or start != TEST_START:
        raise ValueError("unexpected external test context")
    rows, _ = phase.rr.grid._load_full_trace(
        phase.rr.BENCH / "full_source_traces" / f"{dataset}.csv", 4096, 8192
    )
    return rows[start : start + phase.BLOCK]


def test_stage(root, stage, workers):
    verify_frozen(root)
    contexts = [
        (ds, scenario, q, load, TEST_START)
        for ds in phase.SOURCES
        for scenario in ROLES
        for q, load in ((1, "high"), (2, "high"), (1, "low"))
    ]

    def provider(ds, load, start):
        return (
            external_block(ds, start),
            1.0,
            root / "prior.json",
            phase.rr.grid.LOAD_SCALES[ds][load],
        )

    def configure(name, param, prior, ds, rows, start, scenario):
        if name in phase.BASELINES:
            return phase.config(name, prior)
        if name == "phase":
            fixed = phase.config(name, prior)
            fixed["phase_gate"]["freeze_estimator"] = True
            return fixed
        return spec(prior, scenario, True, root / (name + ".npz"))

    phase.run_stage(
        root,
        stage,
        dict.fromkeys(TEST_METHODS[stage]),
        workers,
        contexts=contexts,
        configure=configure,
        data_provider=provider,
    )
    verify_frozen(root)


def spec(prior, scenario, downstream, actor=None, flip=-1, seed=None):
    cfg = phase.config("learned" if actor else "arrival", prior, actor, seed)[
        "phase_gate"
    ]
    intervention = {"flip": flip} if flip >= 0 else {}
    if scenario == "pd_disagg":
        cfg["cross_pool"] = dict(intervention, d_shortest=bool(downstream))
    elif scenario == "colocated":
        cfg["colocated_event"] = intervention
    else:
        raise ValueError("unsupported pool")
    cfg["freeze_estimator"] = True
    return {"phase_gate": cfg}


def train_stage(root, stage, workers):
    if stage not in ("teacher", "online"):
        raise ValueError("invalid training stage")
    data = sg.prepare(root)
    datasets = [sg.identity(stage, i) for i in range(len(sg.WINDOWS[stage]))]
    contexts = [(ds, scenario, 1, "high", 0) for ds in datasets for scenario in ROLES]

    def provider(ds, load, start):
        source = data["windows"][ds]
        if source["stage"] != stage:
            raise ValueError("training window mismatch")
        return source["rows"], 1.0, root / "prior.json", source["scale"]

    def configure(name, param, prior, ds, rows, start, scenario):
        d, index = param
        if scenario == "colocated" and d:
            return None
        actor = root / "sg_bc.npz" if stage == "online" else None
        seed = 6200 + 3 * datasets.index(ds) + (2 if scenario == "colocated" else d)
        return spec(prior, scenario, d, actor, index, seed if actor else None)

    methods = {f"d{d}_{index}": (d, index) for d in (0, 1) for index in FLIPS}
    phase.run_stage(
        root,
        stage,
        methods,
        workers,
        contexts=contexts,
        configure=configure,
        data_provider=provider,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("teacher", "online", *TEST_METHODS))
    p.add_argument("--root", type=Path, default=sg.ROOT)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    root = args.root.resolve()
    if args.stage in TEST_METHODS:
        test_stage(root, args.stage, args.workers)
    else:
        train_stage(root, args.stage, args.workers)


if __name__ == "__main__":
    main()
