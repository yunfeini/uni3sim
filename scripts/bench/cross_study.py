"""One-action interventions on actual native prefill scheduling conflicts."""
import argparse
import json
from pathlib import Path

import run_phase_study as study

ROOT = study.rr.BENCH / "cross_v3"
TRAIN_DS = ("burstgpt2_full", "azure_full")
PD = "pd_disagg"
TEST = 416
REPLICATION = 800
METHODS = {
    "reference": ("v19", "uniboost", "phase", "response"),
    "control": ("arrival", "prompt"),
    "trajectory": ("trajectory_bc",),
    "calibration": ("calibrated",),
    "ablation": ("local_bc", "order_bc", "cross_bc", "cross_ppo", "arrival_ppo"),
    "grid": ("v19", "phase", "response", "cross_ppo"),
    "colocated": ("v19", "uniboost", "phase", "calibrated"),
    "adaptive": ("adaptive", "combined"),
    "adaptive_co": ("adaptive",),
    "interaction": ("interaction_bc", "arrival_interaction", "arrival_bc"),
    "interaction_rep": ("interaction_bc", "arrival_interaction", "arrival_bc"),
    "replication": ("v19", "uniboost", "phase", "calibrated", "adaptive",
                    "cross_bc", "cross_ppo", "combined", "trajectory_bc"),
}


def cross_spec(prior, d_shortest, *, flip=None, actor=None, seed=None, mode="arrival"):
    spec = study.config("learned" if actor else mode, prior, actor, seed)
    cross = dict(d_shortest=d_shortest)
    if flip is not None:
        cross["flip"] = flip
    spec["phase_gate"]["cross_pool"] = cross
    return spec


def interventions(root, workers, online=False):
    stage, start = ("online", 176) if online else ("teacher", 144)
    contexts = [(ds, PD, 1, "high", start) for ds in TRAIN_DS]
    methods = {f"d{d}_{i}": (d, i) for d in (0, 1) for i in range(-1, 6)}
    def configure(name, param, prior, dataset, rows, offset, scenario):
        d, index = param
        if index >= (5 if dataset == "azure_full" else 6):
            return None
        actor = root / "cross_bc.npz" if online else None
        seed = 103 + 2*TRAIN_DS.index(dataset) + d if online else None
        return cross_spec(prior, bool(d), flip=index if index >= 0 else None,
                          actor=actor, seed=seed)
    study.run_stage(root, stage, methods, workers, contexts=contexts, configure=configure)


def evaluation(root, stage, workers):
    contexts = [(ds, "colocated" if stage in ("colocated", "adaptive_co") else PD,
                 q, load, REPLICATION if stage in ("replication", "interaction_rep") else TEST)
                for ds in study.SOURCES
                for q, load in ([(1, "low"), (2, "high")] if stage == "grid" else [(1, "high")])]
    def configure(name, param, prior, dataset, rows, offset, scenario):
        if name in study.BASELINES or name in study.FIXED:
            return study.config(name, prior)
        if name == "calibrated":
            return study.config("phase", root / (dataset + "_prior.json"))
        if name == "adaptive":
            spec = study.config("phase", prior)
        else:
            policy = {"arrival_ppo": "cross_ppo", "combined": "cross_ppo",
                      "arrival_bc": "cross_bc", "arrival_interaction": "interaction_bc"}.get(name, name)
            spec = cross_spec(prior, not name.startswith("arrival_"), actor=root / (policy + ".npz"))
        if name in ("adaptive", "combined"):
            recent = study.config("phase", root / (dataset + "_prior.json"))["phase_gate"]
            spec["phase_gate"].update(recent=recent["prior"], recent_sha256=recent["prior_sha256"])
        return spec
    study.run_stage(root, stage, dict.fromkeys(METHODS[stage]), workers, contexts=contexts,
                    configure=configure)


def whole_teacher(root, workers):
    contexts = [(ds, PD, 1, "high", 144) for ds in TRAIN_DS]
    def configure(name, d, prior, *_):
        return cross_spec(prior, d, mode="phase")
    study.run_stage(root, "whole", {"d0": False, "d1": True}, workers,
                    contexts=contexts, configure=configure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("teacher", "whole", "online", *METHODS))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if args.stage == "whole":
        whole_teacher(args.root.resolve(), args.workers)
    elif args.stage in METHODS:
        evaluation(args.root.resolve(), args.stage, args.workers)
    else:
        interventions(args.root.resolve(), args.workers, args.stage == "online")


if __name__ == "__main__":
    main()
