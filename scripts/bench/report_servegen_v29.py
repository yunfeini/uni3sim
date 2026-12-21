"""Replay P/D decisions and compare identical inputs, including window carry."""

import itertools
import math

import external_servegen_v29 as ex
import numpy as np
import report_long_servegen_v28 as audit
import report_servegen_v25 as panels
import servegen_v29 as study

root = study.root
read = panels.read
write = study.sim.write


def tail_wait(paths):
    delays = sorted(1000 * (p["p_wait"] + p["kv_wait"] + p["d_wait"]) for p in paths)
    return np.mean(delays[-math.ceil(0.1 * len(delays)) :])


def carry(paths):
    points = []
    for t in range(20, math.ceil(max(p["finish"] for p in paths)), 10):
        pending = [r for r in paths if r["arrival"] < t < r["finish"]]
        points.append(
            {
                "t": t,
                "active": len(pending),
                "p_queue": sum(p["p_start"] > t for p in pending),
                "d_queue": sum(
                    p["handoff"] + p["link_wait"] + p["transfer"]
                    <= t
                    < p["handoff"] + p["link_wait"] + p["transfer"] + p["d_wait"]
                    for p in pending
                ),
            }
        )
    return points


def external(long):
    folder = root / ("long" if long else "continuous")
    jobs = itertools.chain(
        ex.old.jobs() if long else ex.jobs("base"),
        ex.jobs("long" if long else "continuous"),
    )
    streams = {}
    audits = []
    windows = []
    cells = []
    details = []
    blocks = []
    boundary = []
    for key, data, job in jobs:
        paths, meta, hist = audit.native(
            key, data, job, minimum_windows=11 if long else 2
        )
        record = dict(zip(audit.names, key, strict=True))
        sha = meta["stream"]
        if sha != streams.setdefault(key[:2], sha):
            raise ValueError("unmatched inputs")
        if len(paths) != (288 if long else 144):
            raise ValueError("wrong panel")
        audits.append(meta)
        windows.extend(hist)
        details.extend(paths)
        score = paths[48 if long else 24 :]
        if not long:
            if max(p["finish"] for p in paths[:24]) >= score[0]["arrival"]:
                raise ValueError("warmup overlap")
            boundary.extend(dict(record, **r) for r in carry(score))
        for span, subset in (
            ("test", score),
            ("first", score[: len(score) // 2]),
            ("last", score[len(score) // 2 :]),
        ):
            stats = audit.metrics(subset)
            if not long:
                stats["batch_tps"] = stats["wall_tps"]
                stats["batch_s"] = stats["wall_s"]
            row = dict(record, span=span, wait_cvar_ms=tail_wait(subset), **stats)
            blocks.append(row)
            if span == "test":
                cells.append(row)
        print(folder.name, key, flush=True)
    if len(cells) != (30 if long else 15) or len(streams) != (6 if long else 3):
        raise ValueError("incomplete external grid")
    audit.pair(blocks)
    for r in blocks:
        b = next(
            b
            for b in blocks
            if b["method"] == "uniboost"
            and all(b[k] == r[k] for k in ("source", "load", "span"))
        )
        r["wait_cvar_ms_pct"] = (
            100 * (r["wait_cvar_ms"] / b["wait_cvar_ms"] - 1)
            if b["wait_cvar_ms"]
            else None
        )
    for name, rows in (
        ("cells", cells),
        ("periods", blocks),
        ("paths", details),
        ("audit", audits),
        ("gamma", windows),
    ):
        write(folder / (name + ".csv"), rows)
    if not long:
        write(folder / "carry.csv", boundary)
    summary = []
    for panel in ("all", "high", "low") if long else ("continuous",):
        for m in (*ex.old.methods, "V29"):
            local = [
                r
                for r in cells
                if r["method"] == m
                and (panel in ("all", "continuous") or panel == r["load"])
            ]
            summary.append(
                dict(
                    panel=panel,
                    method=m,
                    cells=len(local),
                    unsafe=sum(r["unsafe"] for r in local),
                    **{
                        k + "_pct": np.mean([r[k + "_pct"] for r in local])
                        for k in audit.keys
                    },
                )
            )
    write(folder / "summary.csv", summary)
    return summary


def training():
    if study.load(root / "final.json") != study.load(root / "v29_6.json"):
        raise ValueError("wrong checkpoint")
    updates = read(root / "updates.csv")
    if len(updates) != 6:
        raise ValueError("missing step")
    v28 = study.load(study.prev.root / "final.json")
    for row in updates:
        m = row["method"]
        step = int(row["step"])
        model = study.load(root / f"{m}_{step}.json")
        del model["prefill"]["delay"]
        if model != v28:
            raise ValueError("unexpected base update")
        a, data = study.sim.prev.grid(step)
        method = m if step > 4 else "v29"
        prior = root / ("teacher.json" if step == 4 else f"{m}_{step - 1}.json")
        if study.load(a.root / method / "actor.json") != study.load(prior):
            raise ValueError("off-policy")
        events = [
            e
            for *_, ev in study.sim.sim.episodes(a, data, method, True)
            for e in ev
            if e["role"] == "prefill"
        ]
        if (
            len(events) != int(row["events"])
            or sum(e["action"] for e in events) != int(row["changes"])
            or min(float(row[k]) for k in ("entropy", "delta")) <= 0
        ):
            raise ValueError("training evidence")
    out = []
    for split, n in (("stress", 6), ("validation", 8)):
        rows = read(root / (split + ".csv"))
        for method in ("UB", "v25", "v27", "v28", "v29_bc", "v29_plain", "v29"):
            local = [r for r in rows if r["method"] == method]
            if len(local) != n or len({(r["client"], r["window"]) for r in local}) != n:
                raise ValueError("validation coverage")
            out.append(panels.summarize(local, method, split))
    write(root / "servegen.csv", out)


if __name__ == "__main__":
    training()
    write(root / "summary.csv", external(False) + external(True))
