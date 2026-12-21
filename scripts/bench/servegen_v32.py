"""Branch from identical native-order AA states to feasible action sets."""

import servegen_v31 as prev

from src.serving.schedule.policy.set_actor import options

sim = prev.sim
root = prev.root.with_name("servegen_v32")


def probes():
    result = {}
    for w in prev.inputs("teacher"):
        for role in sim.roles:
            candidates = []
            for lane in range(w["q"]):
                pools, _ = prev.raw(w, lane, "AA")
                for j, e in enumerate(pools[role + "-0"]["phase_gate"]["trajectory"]):
                    menu = options(e["x"], e["free"], role, e.get("available"))
                    assert e["selected"] == menu["native"] and e["window"] == 0
                    candidates.append((len(menu), len(e["x"]), -j, lane, menu))
            if candidates:
                _, _, neg, lane, menu = max(candidates, key=lambda t: t[:4])
                for action in list(menu)[1:]:
                    result[f"set{len(result)}"] = {
                        "name": w["name"],
                        "lane": lane,
                        "event": -neg,
                        "role": role,
                        "arm": "AA",
                        "action": action,
                    }
    return result


def branch(p):
    m = prev.branch(p)
    m[p["role"]]["probe_set"] = p["action"]
    return m


if __name__ == "__main__":
    data = probes()
    print(len(data), flush=True)
    sim.pin(root / "probes.json", data)
    sim.rollout(
        "teacher",
        {m: lambda w, p=p: branch(p) for m, p in data.items()},
        data=prev.inputs("teacher"),
        destination=root,
        include=lambda w, i, m: (w["name"], i) == (data[m]["name"], data[m]["lane"]),
    )
