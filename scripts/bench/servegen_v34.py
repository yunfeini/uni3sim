"""Enumerate all feasible single deviations from each V30 AA training lane."""

import servegen_v33 as guard

prior = guard.prior
sim = guard.sim
root = guard.root.with_name("servegen_v34")


def probes():
    result = {}
    coverage = []
    for w in prior.prev.inputs("teacher"):
        for lane in range(w["q"]):
            pools, _ = prior.prev.raw(w, lane, "AA")
            for role in sim.roles:
                for j, e in enumerate(pools[role + "-0"]["phase_gate"]["trajectory"]):
                    menu = guard.menu(e, role)
                    assert menu["native"] == e["selected"] and e["window"] == 0
                    row = {"name": w["name"], "role": role, "lane": lane, "event": j}
                    coverage.append(dict(**row, options=len(menu)))
                    for action in list(menu)[1:]:
                        result[f"cf34_{len(result)}"] = dict(
                            row, arm="AA", action=action
                        )
    sim.pin(root / "probes.json", result)
    sim.write(root / "coverage.csv", coverage)
    return result


def branch(p):
    m = prior.branch(p)
    m[p["role"]].update(guard.guard(p["role"]))
    return m


if __name__ == "__main__":
    data = probes()
    print(len(data), flush=True)
    sim.rollout(
        "teacher",
        {m: lambda w, p=p: branch(p) for m, p in data.items()},
        data=prior.prev.inputs("teacher"),
        destination=root,
        include=lambda w, i, m: (w["name"], i) == (data[m]["name"], data[m]["lane"]),
    )
