"""Verify rollout provenance and decompose the return of a single P or co action."""

import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import run_servegen_v5 as sim
import servegen_calibration as cal
import train_cross as tc
from collect_policy_episodes import reward_from_payload
from phase_gate import FEATURES

phase = sim.run.phase


def verified(root, stage, *, extra_specs=None):
    if stage in ("interventions", "evaluation", "supplement"):
        sim.lock(root)
        split = "validation"
    elif stage in ("teacher", "online"):
        split = stage
    else:
        raise ValueError("unknown grid")
    windows = cal.prepare(root, split)
    blocks = cal.blocks(windows)
    kernel = cal.selection(root)["kernel"]
    expected = {}
    if stage == "supplement":
        if not extra_specs:
            raise ValueError("missing supplementary plan")
        expected = extra_specs
    else:
        for ds, role, q, level, _ in sim.grid(windows, stage):
            for name in sim.methods(stage):
                spec = sim.policy(
                    root, stage, role, name, ds, list(blocks).index(ds), kernel
                )
                if spec is not None:
                    expected[(ds, role, q, level, name)] = spec
    return verify_grid(root, stage, blocks, expected)


def verify_grid(root, stage, blocks, expected):
    """Check the complete native grid against reconstructed inputs and specs."""
    path = root / stage / "lanes.jsonl"
    records = [json.loads(s) for s in path.read_text().splitlines()]
    if len(records) != len(expected) or {tuple(r["key"]) for r in records} != set(
        expected
    ):
        raise ValueError("incomplete or foreign grid")
    groups = defaultdict(dict)
    with TemporaryDirectory() as tmp:
        hashes = {
            ds: phase.rr.grid._write_trace(Path(tmp) / f"{ds}.csv", b["rows"])
            for ds, b in blocks.items()
        }
    for r in records:
        key = tuple(r["key"])
        ds, role, _q, _level, policy = key
        b = blocks[ds]
        if set(r["lanes"]) != {"0"}:
            raise ValueError("invalid lanes")
        rec = r["lanes"]["0"][1]
        f = Path(rec["result_json"]).resolve()
        folder = root / stage / "q1/lane0" / role / ds
        if not f.is_relative_to(folder) or not Path(
            rec["log"]
        ).resolve().is_relative_to(folder):
            raise ValueError("wrong source")
        payload = json.loads(f.read_text())
        arrival = payload["arrival_process"]
        with open(rec["log"]) as stream:
            cmd = stream.readline()
        spec = expected[key]["phase_gate"]
        if (
            hashes[ds] != payload["request_source"]["trace"]["source_sha256"]
            or abs(arrival["arrival_rate_scale"] - b["scale"]) > 5.1e-7
            or json.dumps(spec, sort_keys=True) not in cmd
            or f".{f.stem}.tmp.json" not in cmd
        ):
            raise ValueError(f"wrong native trace or policy {key}")
        scale = sum(x["input_tokens"] + x["output_tokens"] for x in b["rows"]) / (
            phase.BLOCK * 250
        )
        reward, parts, metrics = reward_from_payload(
            payload, requests=phase.BLOCK, k=4, rate=250.0, service_scale_s=scale
        )
        if (
            metrics["completed_requests"] != phase.BLOCK
            or abs(reward - rec["reward"]) > 1e-9
        ):
            raise ValueError("reward or completion mismatch")
        pools = phase.rr.grid.policy_stats_by_pool(payload)
        gates = {s["phase_gate"]["role"]: s["phase_gate"] for s in pools.values()}
        if set(gates) != ({"prefill", "decode"} if role == sim.PD else {"colocated"}):
            raise ValueError("deployment mismatch")
        if any(
            g["updates"]
            for g in gates.values()
            if spec.get("freeze_estimator", False) or g["role"] == "prefill"
        ):
            raise ValueError("leaked estimator update")
        group = groups[key[:-1]]
        signature = arrival["request_stream_sha256"]
        if any(row["signature"] != signature for row in group.values()):
            raise ValueError("inconsistent streams")
        group[policy] = {
            "reward": reward,
            "parts": parts,
            "pools": gates,
            "signature": signature,
            "status": payload["performance_timing_status"],
            "metrics": metrics,
        }
    return groups


def contribution(base, alt, i, role):
    event = tc.pair(base, alt, i, role)
    sign = 1 if event["state"]["action"] else -1
    # Reward is the negative sum of costs. The sign always denotes short minus arrival.
    event["components"] = {
        k: sign * (alt["parts"][k] - v) for k, v in base["parts"].items()
    }
    if not math.isclose(
        sum(event["components"].values()), event["delta_shortest"], abs_tol=1e-9
    ):
        raise ValueError("reward accounting failed")
    event.update(tc.teacher_label(event))
    return event


def events(groups):
    rows = []
    for (ds, scenario, _, level), runs in sorted(groups.items()):
        role = "prefill" if scenario == sim.PD else "colocated"
        for d in range(2) if role == "prefill" else [0]:
            base = runs[f"d{d}_-1"]
            indices = sorted(
                int(name.split("_")[1])
                for name in runs
                if name.startswith(f"d{d}_") and name != f"d{d}_-1"
            )
            for i in indices:
                alt = runs[f"d{d}_{i}"]
                if i >= len(base["pools"][role]["trajectory"]):
                    if base != alt:
                        raise ValueError("unreached flip changed outcome")
                    continue
                rows.append(
                    {
                        "dataset": ds,
                        "role": role,
                        "load": level,
                        "d": d,
                        **contribution(base, alt, i, role),
                    }
                )
    return rows


def contrasts(rows):
    paired = defaultdict(dict)
    for row in rows:
        if row["role"] == "prefill":
            paired[row["dataset"], row["index"]][row["d"]] = row
    for (ds, i), pair in paired.items():
        if set(pair) != {0, 1}:
            continue
        a, b = pair[0], pair[1]
        left, right = a["state"], b["state"]
        x = left["x"].copy()
        if x[len(FEATURES)] != 0:
            raise ValueError("bad downstream rule")
        x[len(FEATURES)] = 1.0
        if {**left, "x": x} != right:
            continue
        components = {k: b["components"][k] - v for k, v in a["components"].items()}
        scale = max(
            0.1, sum(abs(r[k]) for r in (a, b) for k in ("reward", "alternate")) / 4
        )
        delta = b["delta_shortest"] - a["delta_shortest"]
        valid = a["used"] and b["used"]
        yield (
            {
                "dataset": ds,
                "index": i,
                "load": a["load"],
                "informative": valid,
                "delta0": a["delta_shortest"],
                "delta1": b["delta_shortest"],
                "reversal": valid and a["delta_shortest"] * b["delta_shortest"] < 0,
                "interaction": delta,
                "relative": delta / scale,
                **components,
            },
            a,
            b,
        )
