"""Verify the frozen policy choice against only the 12 prior warm completions."""

import json

import diagnose_servegen_v21 as previous
import external_servegen_v20 as harness
import report_servegen_v22 as report

ref, root = harness.ref, report.root


def verify(a, method):
    folder = {"V22": root, "Roll": root / "rolling", "V22b": root / "extended"}[method]
    lock = json.loads((folder / "external_lock.json").read_text())
    model = json.loads((folder / "actor.json").read_text())
    if lock != {
        "profile": ref.exp.sg.sha(report.study.PRIOR),
        "model": ref.exp.sg.sha(folder / "actor.json"),
        "prior": ref.exp.sg.sha(a.source / "prior.json"),
    }:
        raise ValueError("changed external lock")
    cells = report.read(folder / "external.csv")
    records = []
    margins = []
    for (ds, level, m), prefix, block, job in ref.warm.jobs(a):
        if m != "uniboost":
            continue
        raw = json.loads(
            (
                folder
                / "external"
                / (ds + "_" + level)
                / "results"
                / f"{ds}_{level}_s1_{method}.json"
            ).read_text()
        )
        _, base, _ = ref.checked(*job)
        if (
            raw["arrival_process"]["request_stream_sha256"]
            != base["arrival_process"]["request_stream_sha256"]
        ):
            raise ValueError("unmatched native stream")
        gate = ref.rr.grid.policy_stats_by_pool(raw)["decode-0"]["phase_gate"]
        cfg = {
            "model": model,
            "profile": report.train.shared(),
            "limit": 3,
            "handoff": "renew",
        }
        ev = report.table.events(gate, cfg)
        if set(ev) - {len(prefix)}:
            raise ValueError("unexpected window")
        events = ev[len(prefix)]
        hist = []
        for p in prefix:
            if p["output_tokens"] > 1:
                hist = report.upper.append_window(
                    hist, [(p["input_tokens"], p["output_tokens"])]
                )
        profile = report.upper.rolling(hist, cfg["profile"])
        n = sum(map(len, hist))
        report.check_route(events, profile, n, model)
        if method == "Roll":
            fixed = json.loads(
                (
                    report.train.fit.root
                    / "external"
                    / (ds + "_" + level)
                    / "results"
                    / f"{ds}_{level}_s1_V21.json"
                ).read_text()
            )
            prior = ref.rr.grid.policy_stats_by_pool(fixed)["decode-0"]["phase_gate"][
                "trajectory"
            ]
            if (
                fixed["arrival_process"]["request_stream_sha256"]
                != raw["arrival_process"]["request_stream_sha256"]
            ):
                raise ValueError("V21 external trace mismatch")
            # Only compare the common trajectory up to and including any divergence.
            for e, b in zip(events, prior):
                if any(e[k] != b[k] for k in ("t", "pair", "candidates")) or any(
                    e["obs"][k] != v for k, v in b["obs"].items()
                ):
                    raise ValueError("different shared prefix")
                old = previous.score(b, model["lower"], cfg["profile"])
                new = previous.score(e, model["lower"], profile)
                margins.append(
                    {
                        "source": ds,
                        "load": level,
                        "now": e["t"],
                        "backlog": e["obs"]["kv"]["pending"],
                        "shared_q99": cfg["profile"]["decode"]["log_q"][4],
                        "q99": profile["decode"]["log_q"][4],
                        "shared_net": old["net"],
                        "net": new["net"],
                        "delta_score": new["net"] - old["net"],
                        "shared_action": b["action"],
                        "swaps": e["action"],
                    }
                )
                if e["action"] != b["action"]:
                    break
        (cell,) = [r for r in cells if r["source"] == ds and r["load"] == level]
        if (
            int(cell["swaps"]) != sum(e["action"] for e in events)
            or len(events) != int(cell["events"])
            or len(block) != int(cell["n"])
        ):
            raise ValueError("wrong counts")
        records.append(
            {
                "source": ds,
                "load": level,
                "method": method,
                "history": n,
                "choice": (events[0]["obs"]["arm"] if method != "Roll" else "Roll")
                if events
                else "none",
                "events": len(events),
                "swaps": int(cell["swaps"]),
                "q50": profile["decode"]["log_q"][1],
                "q99": profile["decode"]["log_q"][4],
            }
        )
    if margins:
        ref.exp.cal.write(root / "external_margins.csv", margins)
    return records


if __name__ == "__main__":
    a = ref.train.options()
    ref.exp.cal.write(
        root / "external_routes.csv",
        verify(a, "V22") + verify(a, "Roll") + verify(a, "V22b"),
    )
