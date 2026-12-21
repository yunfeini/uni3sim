"""Fit shared P/colocated event actor exclusively on matched ServeGen rollouts."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import run_servegen as run
import servegen_data as sg
import torch
import train_cross as tc
import train_phase_gate as train
from phase_gate import CROSS_FEATURES


def expected_keys(stage):
    if stage not in ("teacher", "online"):
        raise ValueError("unsupported fit split")
    return {
        (sg.identity(stage, i), scenario, 1, "high", f"d{d}_{flip}")
        for i in range(len(sg.WINDOWS[stage]))
        for scenario in run.ROLES
        for d in (range(2) if scenario == "pd_disagg" else [0])
        for flip in run.FLIPS
    }


def checked_episodes(root, stage, data):
    path = root / stage / "lanes.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = expected_keys(stage)
    if len(records) != len(expected) or {tuple(r["key"]) for r in records} != expected:
        raise ValueError(
            "training grid must contain only the specified ServeGen windows"
        )
    with TemporaryDirectory() as tmp:
        hashes = {
            ds: run.phase.rr.grid._write_trace(Path(tmp) / f"{ds}.csv", w["rows"])
            for ds, w in data["windows"].items()
            if w["stage"] == stage
        }
    for row in records:
        ds = row["key"][0]
        rec = row["lanes"]["0"][1]
        result = Path(rec["result_json"]).resolve()
        if not result.is_relative_to(root / stage) or rec["dataset"] != ds:
            raise ValueError("foreign episode")
        payload = json.loads(result.read_text())
        if (
            payload["request_source"]["trace"]["source_sha256"] != hashes[ds]
            or abs(
                payload["arrival_process"]["arrival_rate_scale"]
                - data["windows"][ds]["scale"]
            )
            > 5.1e-7
            or rec["metrics"]["completed_requests"] != run.phase.BLOCK
        ):
            raise ValueError("episode does not match the reconstructed ServeGen trace")
    return train.episodes(path)


def paired_events(groups):
    events = []
    for ctx, policies in sorted(groups.items()):
        role = "prefill" if ctx[1] == "pd_disagg" else "colocated"
        for d in range(2) if role == "prefill" else [0]:
            base = policies[f"d{d}_-1"]
            n = len(base["pools"][role]["trajectory"])
            for i in run.FLIPS:
                if i < 0:
                    continue
                alt = policies[f"d{d}_{i}"]
                if i >= n:
                    if base["reward"] != alt["reward"] or base["pools"] != alt["pools"]:
                        raise ValueError(
                            "unreached intervention changed the trajectory"
                        )
                    continue
                event = tc.pair(base, alt, i, role)
                events.append(dict(dataset=ctx[0], role=role, d=d, **event))
    return events


def fit(root, online):
    torch.set_num_threads(1)
    torch.manual_seed(27)
    data = sg.prepare(root)
    events = paired_events(checked_episodes(root, "teacher", data))
    batch = tc.teacher(events, len(CROSS_FEATURES))
    actor = train.clone(batch)
    train.save(actor, root / "sg_bc.npz", CROSS_FEATURES)
    for e in events:
        e.update(tc.teacher_label(e))
    (root / "teacher_map.json").write_text(json.dumps(events, indent=2))
    history = {
        "seed": 27,
        "counts": Counter(e["role"] for e in events),
        "informative": Counter(e["role"] for e in events if e["used"]),
        "teacher_loss": float(train.bc_loss(actor, batch).detach()),
    }
    if online:
        fresh = paired_events(checked_episodes(root, "online", data))
        rows = []
        for e in fresh:
            step = e["state"]
            e["advantage"] = tc.event_advantage(e)
            rows.append((step["x"], step["action"], step["logp"], e["advantage"], 1.0))
        (root / "online_events.json").write_text(json.dumps(fresh, indent=2))
        opt = torch.optim.Adam(actor.parameters(), lr=0.006)
        history["ppo"] = train.optimize(actor, opt, batch, rows, 0.25, [])
        train.save(actor, root / "sg_ppo.npz", CROSS_FEATURES)
        run.freeze(root)
    print(history)
    (root / ("training.json" if online else "cloning.json")).write_text(
        json.dumps(history, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=sg.ROOT)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    fit(args.root.resolve(), args.online)
