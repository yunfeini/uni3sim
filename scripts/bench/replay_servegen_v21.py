"""Re-run every active 12-request regression client and verify matched branches."""

import argparse
import json

import train_servegen_v21 as fit

sim, table = fit.sim, fit.table
root = fit.root / "replay"


def stream(a, c, w, m):
    ds, rows, cfg = sim.stream(a, c, w, m)
    del cfg["phase_gate"]["decode_event"]["refresh"]
    return ds, rows, cfg


def replay():
    a = argparse.Namespace(source=sim.exp.cal.ROOT, root=root, workers=2)
    rows = {}
    work = []
    model = fit.load()
    for split in ("holdout", "fresh", "new"):
        ref = sim.run.ROOT / split
        cases = json.loads((ref / "streams.json").read_text())
        for r in fit.enrich(split):
            plan = fit.train.chosen(r, model)
            c = r["client"]
            rows.setdefault(c, {}).update(
                {b["window"]: k for b, k in zip(r["items"], plan, strict=True)}
            )
        for key, w in cases.items():
            c = int(key)
            if any(rows[c].values()):
                work.append(
                    (
                        c,
                        dict(
                            w,
                            profile=json.loads((ref / "profiles.json").read_text())[
                                key
                            ],
                            source_split=split,
                        ),
                        "actor",
                    )
                )
    sim.run.old.study.previous.prev.v15.launch(a, work, stream)
    output = []
    for c, w, m in work:
        split = w["source_split"]
        ref = argparse.Namespace(
            source=a.source, root=sim.run.ROOT / split, split=split
        )
        bank, records = table.bank(
            argparse.Namespace(
                reference=ref, root=ref.root, source=a.source, split=split
            ),
            c,
            w,
            table.MENU,
        )
        ds, req, cfg = stream(a, c, w, m)
        groups, pools, _ = sim.run.audit.read(root / m, ds, m, req, cfg)
        d = cfg["phase_gate"]["decode_event"]
        ev = table.events(pools["decode-0"]["phase_gate"], d)
        for role, p in pools.items():
            sim.run.audit.check_updates(groups, role, "UB", p["window_records"])
        for j, g in enumerate(groups):
            arm = table.MENU[rows[c][j]]
            table.paired(bank[arm][j], g)
            actual = next((i + 1 for i, e in enumerate(ev[j]) if e["action"]), 0)
            if actual != rows[c][j] or len(ev[j]) != (actual or len(records[j])):
                raise ValueError("stopping decision drift")
            for live, prior in zip(ev[j], records[j]):
                if any(live[k] != prior[k] for k in ("t", "candidates", "pair")) or any(
                    live["obs"][k] != v for k, v in prior["obs"].items()
                ):
                    raise ValueError("unmatched decision")
            for e in ev[j]:
                kv = fit.snapshot(g, e["t"])
                if not all(abs(kv[k] - v) < 1e-8 for k, v in e["obs"]["kv"].items()):
                    raise ValueError(("different live state", kv, e))
            output.append(
                {
                    "client": c,
                    "window": j,
                    "warm": int(j < 12),
                    "choice": arm,
                    "events": len(ev[j]),
                    "swaps": sum(e["action"] for e in ev[j]),
                }
            )
        print("verified", split, c, flush=True)
    sim.exp.cal.write(root / "verified.csv", output)


if __name__ == "__main__":
    replay()
