"""Per-request delay decomposition and verification of historical observations."""

from collections import Counter

import numpy as np
import servegen_v23 as sim

from src.serving.schedule.policy import strategy_map


def check_profile(ev, profile):
    v = [q / 5 for side in ("prefill", "decode") for q in profile[side]["log_q"]]
    for e in ev:
        if not np.allclose(np.asarray(e["x"])[:, -len(v) :], v, atol=1e-9, rtol=0):
            raise ValueError("rolling features differ from previous completions")


def track(a, c, w, m):
    base = sim.read(a, c, w, "UB")[0]
    live, events, _ = sim.read(a, c, w, m)
    hist = []
    for j, (ref, g, ev) in enumerate(zip(base, live, events, strict=True)):
        check_profile(ev, strategy_map.rolling(hist, sim.upper.shared()))
        hist = strategy_map.append_window(
            hist, [(p["x"], p["y"]) for p in g if p["handed_off"]]
        )
        if not j:
            continue
        skipped = Counter()
        for e in ev:
            for i in set(range(e["free"])) - set(e["selected"]):
                skipped[e["candidates"][i]] += 1
        reference = {p["request_id"]: p for p in ref}
        baseline_rank = {
            p["request_id"]: k + 1
            for k, p in enumerate(sorted(ref, key=lambda p: -p["e2e"]))
        }
        for k, p in enumerate(sorted(g, key=lambda p: -p["e2e"])):
            rid = p["request_id"]
            old = reference[rid]
            delta = {s + "_ms": (p[s] - old[s]) * 1000 for s in sim.audit.STAGES}
            diff = (p["e2e"] - old["e2e"]) * 1000
            if abs(sum(delta.values()) - diff) > 1e-6:
                raise ValueError("path accounting mismatch")
            yield {
                "source": c,
                "load": ("low", "high")[j - 1],
                "method": m,
                "request": rid,
                "rank": k + 1,
                "base_rank": baseline_rank[rid],
                "skipped": skipped[rid],
                "tokens": p["y"],
                "base_ms": old["e2e"] * 1000,
                "e2e_ms": p["e2e"] * 1000,
                "diff_ms": diff,
                **delta,
            }


if __name__ == "__main__":
    a, data = sim.grid(-1, 1)
    rows = [
        r
        for m in ("bc", "scratch", "warm")
        for c, w in data.items()
        for r in track(a, c, w, m)
    ]
    sim.exp.cal.write(sim.ROOT / "paths.csv", rows)
