"""Reconstruct input signatures and check every PD action in the V11 menu."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import history_servegen_v11 as history
import servegen_v11 as study
from compare_replicas import merge

rr = history.rr
sim = study.sim
cal = study.cal
sha = study.sg.sha


def read(stage):
    runs = {}
    for line in (stage / "lanes.jsonl").read_text().splitlines():
        rec = json.loads(line)
        k = tuple(rec["key"])
        if k in runs:
            raise ValueError("duplicate context")
        runs[k] = rec["lanes"]
    return runs


def verify(folder, key, records, b, digest, spec, method):
    ds, sc, q, _, name = key
    if sc != sim.PD or q != 1 or set(records) != {"0"}:
        raise ValueError("expected one PD pair")
    root = folder / "q1/lane0"
    trace = root / "traces" / (ds + ".csv")
    memory = folder / "configs/runtime_memory_policy_pd.json"
    args = rr.simulation_args(root / sc, sc, memory)
    config, policy = rr.grid._policy_config_and_policy(args, spec)
    path = root / sc / ds / "results" / f"{ds}_s{b['scale']:g}_{name}.json"
    argv = rr.grid._runner_argv(
        args,
        trace,
        digest,
        b["scale"],
        policy,
        config,
        path.with_name(f".{path.stem}.tmp.json"),
    )
    delay, rec = records["0"]
    with open(rec["log"]) as stream:
        if (
            delay
            or Path(rec["result_json"]) != path
            or sha(trace) != digest
            or stream.readline().strip() != " ".join(argv)
        ):
            raise ValueError(f"launch mismatch: {path}")
    row, sig = merge(key, records)
    if row["completed_requests"] != 24 or sig != [
        (digest, float(f"{b['scale']:.6f}"), 0.0)
    ]:
        raise ValueError("different arrivals, inputs or request count")
    raw = json.loads(path.read_text())
    pools = rr.grid.policy_stats_by_pool(raw)
    if set(pools) != {"prefill-0", "decode-0"} or any(
        s["policy"] != policy for s in pools.values()
    ):
        raise ValueError("incorrect pool")
    audit = {}
    for role, letter in zip(("prefill", "decode"), method[:2], strict=True):
        pool = pools[role + "-0"]
        audit[role + "_windows"] = pool["windows_finalized"]
        audit[role + "_gamma"] = pool["gamma"] if policy == "uniboost" else None
        audit[role + "_events"] = None
        if policy == "uniboost":
            if not pool["windows_finalized"] and pool["gamma"] != config.get(
                "gamma_initial", 0.1
            ):
                raise ValueError("incorrect initial gamma")
        else:
            gate = pool["phase_gate"]
            expected = "arrival" if letter == "A" else "phase"
            if (
                gate["mode"] != expected
                or gate["role"] != role
                or gate["events"] != len(gate["trajectory"])
                or any(e["action"] != int(letter == "S") for e in gate["trajectory"])
            ):
                raise ValueError(f"wrong order: {key}")
            audit[role + "_events"] = gate["events"]
    return {
        **row,
        "policy": method,
        **audit,
        "end_s": raw["schedule_end_time_s"],
        "stream": raw["arrival_process"]["request_stream_sha256"],
        "origin": folder.name,
    }


def audit(a):
    windows = study.prepare(a)
    profiles = history.profiles(a, windows)
    stages = {}
    memory = sha(a.source / "teacher/configs/runtime_memory_policy_pd.json")
    seen = set()
    result = []
    with TemporaryDirectory() as tmp, history.warm_specs(profiles) as warm:
        for (split, draw), data in windows.items():
            for ds, b in cal.blocks(data).items():
                digest = rr.grid._write_trace(Path(tmp) / "lane.csv", b["rows"])
                group = []
                for m in history.MENU:
                    old = study.cached(split, draw, m)
                    if old:
                        stage, name = old
                        folder = a.source / stage
                        config = sim.policy(
                            a.source,
                            stage,
                            sim.PD,
                            name,
                            ds,
                            0,
                            cal.selection(a.source)["kernel"],
                        )
                    elif m == history.WARM:
                        folder = a.root / f"warm_{draw}"
                        name = m
                        config = warm[b["dataset"]]
                    else:
                        folder = a.root / f"draw_{draw}"
                        name = m
                        config = study.config(a, m)
                    if folder not in stages:
                        if memory != sha(
                            folder / "configs/runtime_memory_policy_pd.json"
                        ):
                            raise ValueError("PD settings changed")
                        stages[folder] = read(folder)
                    key = (ds, sim.PD, 1, b["load"], name)
                    seen.add((folder, key))
                    row = verify(folder, key, stages[folder][key], b, digest, config, m)
                    group.append(
                        {
                            "split": split,
                            "draw": draw,
                            "client": data[b["dataset"]]["client"],
                            "profile": b["dataset"],
                            **row,
                        }
                    )
                if len({r["stream"] for r in group}) != 1:
                    raise ValueError("unmatched streams")
                result.extend(group)
    if any(
        (folder, key) not in seen
        for folder, runs in stages.items()
        if folder.parent == a.root
        for key in runs
    ):
        raise ValueError("foreign rows")
    return result


if __name__ == "__main__":
    args = study.options()
    rows = audit(args)
    cal.write(args.root / "episodes.csv", rows)
    print(len(rows), "PD rollouts verified")
