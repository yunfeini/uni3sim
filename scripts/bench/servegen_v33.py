"""Matched suffix permutations on ServeGen training traffic only."""

from copy import deepcopy

import numpy as np
import servegen_v32 as prior

from src.serving.schedule.policy.set_actor import constrained

sim = prior.sim
root = prior.root.with_name("servegen_v33")


def guard(r):
    return {
        "protect_skipped": True,
        "age_limit": float(np.log1p(250) / (5 if r == "prefill" else 4)),
    }


def menu(e, r):
    return constrained(
        e["x"], e["free"], dict(role=r, budget=e.get("available"), **guard(r))
    )


def cases():
    data = []
    for w in prior.prev.inputs("teacher"):
        for r in sim.roles:
            candidates = []
            for i in range(w["q"]):
                pools, _ = prior.prev.raw(w, i, "AA")
                rows = w["rows"][i :: w["q"]]
                for j, e in enumerate(pools[r + "-0"]["phase_gate"]["trajectory"]):
                    options = menu(e, r)
                    start = sum(
                        v["arrival_s"] - rows[0]["arrival_s"] <= e["t"] + 1e-5
                        for v in rows
                    )
                    if len(options) > 1 and len(rows) - start >= 4:
                        candidates.append(
                            (len(options), len(e["x"]), -j, i, start, options)
                        )
            if not candidates:
                continue
            _, _, neg, i, start, options = max(candidates, key=lambda a: a[:4])
            source = w["rows"][i :: w["q"]]
            for draw in (1, 2):
                seed = 330000 + len(data)
                copy = deepcopy(w)
                order = np.random.default_rng(seed).permutation(
                    range(start, len(source))
                )
                for idx, other in enumerate(order, start):
                    for key in ("input_tokens", "output_tokens"):
                        copy["rows"][i + idx * w["q"]][key] = source[other][key]
                copy.update(
                    name=f"sg_v33_{seed}",
                    origin=w["name"],
                    lane=i,
                    role=r,
                    event=-neg,
                    start=start,
                    draw=draw,
                    shuffle_seed=seed,
                    actions=list(options),
                )
                data.append(copy)
    sim.pin(root / "teacher/inputs.json", data)
    return data


def branch(w, m):
    if m == "native":
        return sim.study.teacher("AA")
    actor = prior.branch(
        {"arm": "AA", "action": m, "role": w["role"], "event": w["event"]}
    )
    actor[w["role"]].update(guard(w["role"]))
    return actor


if __name__ == "__main__":
    data = cases()
    print(len(data), sum(len(w["actions"]) for w in data), flush=True)
    sim.rollout(
        "teacher",
        {m: lambda w, m=m: branch(w, m) for m in ("native", "short", "swap")},
        data=data,
        destination=root,
        include=lambda w, i, m: i == w["lane"] and m in w["actions"],
    )
