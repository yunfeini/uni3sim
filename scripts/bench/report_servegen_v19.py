"""Native rollouts, paired load-level bounds, and event-level interactions."""

import json
from statistics import mean

import train_servegen_v19 as train

table, exp, root, joint = train.table, train.exp, train.root, train.joint
run = table.run
audit = table.audit


def ceiling(bank, ids, menu):
    paths = [p for j in ids for p in bank["A"][0][j]]
    items = []
    for j in ids:
        variants = {}
        for m in menu:
            g = bank[m][0][j]
            variants[m] = {
                "latency": [p["e2e"] for p in g],
                "busy": audit.score([g])["busy_s"],
            }
        items.append({"arms": variants, "n": 1})
    ub = table.score(bank, ids, ["UB"] * len(ids))
    rec = {
        "items": items,
        "ub": ub,
        "tokens": sum(p["y"] for p in paths),
        "scale": mean(p["x"] + p["y"] for p in paths) / 250,
    }
    score = train.enumerate_scores(rec, menu)
    k = max(
        (i for i, bad in enumerate(score["breaches"]) if not bad),
        key=lambda i: score["gain"][i],
        default=None,
    )
    if k is None or score["gain"][k] <= 1e-10:
        return ["UB"] * len(ids)
    index = k
    result = []
    for _ in ids:
        result.append(menu[index % len(menu)])
        index //= len(menu)
    result.reverse()
    measured = table.score(bank, ids, result)
    if abs(
        measured["reward"] - ub["reward"] - score["gain"][k]
    ) > 1e-8 or not table.old.bound.allowed(measured, ub):
        raise ValueError("incorrect constrained bound")
    return result


def plan(offers, profile, model):
    return {
        j: joint.select(e["obs"], profile, e["action"], model)
        for j, e in offers.items()
    }


def interaction(bank, ids, offers, meta):
    result = []
    for j in ids:
        if j not in offers:
            continue
        v = {m: audit.score([bank[m][0][j]]) for m in joint.ARMS}
        p = {d: v["P" + d]["reward"] - v[d]["reward"] for d in ("A", "S", "R")}
        obs = offers[j]["obs"]
        result.append(
            dict(
                **meta,
                window=j,
                width=offers[j]["action"],
                candidates=len(obs["prompt"]),
                running=obs["pressure"][0],
                queued=obs["pressure"][1],
                reserved=obs["pressure"][2],
                blocked=obs["pressure"][3],
                backlog=len(obs["backlog"]),
                p_A=p["A"],
                p_S=p["S"],
                p_R=p["R"],
                **{
                    "changed_" + m: sum(
                        abs(x["finish"] - y["finish"]) > 1e-8
                        for x, y in zip(
                            bank[m][0][j], bank[m[:-1] + "A"][0][j], strict=True
                        )
                    )
                    for m in ("S", "R", "PS", "PR")
                },
                reverse=int(min(p.values()) < -1e-8 and max(p.values()) > 1e-8),
                d_change=int(
                    max(
                        abs(v[m]["reward"] - v[m[:-1] + "A"]["reward"])
                        for m in ("S", "R", "PS", "PR")
                    )
                    > 1e-8
                ),
            )
        )
    return result


def report(a):
    suite = run.cases(a)
    complete = a.split in ("teacher", "holdout", "fresh")
    router = train.load()
    pre = json.loads((root / "prefill.json").read_text())
    if pre["training"] != train.fingerprint():
        raise ValueError("stale P control")
    profiles = json.loads((a.root / "profiles.json").read_text())
    cells, events, account = [], [], []
    for c, w in suite.items():
        bank = table.control(a, c, w)
        offers = {
            e["window"]: e
            for e in bank["PA"][1]["prefill-0"]["phase_gate"]["subset_events"]
            if e["action"]
        }
        if complete:
            for m in run.ARMS:
                bank[m] = table.read(a, c, w, m)
                table.replay(bank, m)
        behavior = plan(offers, profiles[str(c)], router)
        ablation = plan(offers, profiles[str(c)], pre)
        if a.split != "teacher":
            bank["joint"] = table.read(a, c, w, "joint")
            live = table.replay(bank, "joint", router)
            for j, record in enumerate(live):
                pred = behavior.get(j, "A")
                if pred != record["choice"]:
                    raise ValueError("wrong online choice")
                if complete:
                    table.old.old.verify(bank[pred][0][j], bank["joint"][0][j], (), ())
                arrival = "PA" if pred.startswith("P") else "A"
                changed = sum(
                    abs(p["finish"] - q["finish"]) > 1e-8
                    for p, q in zip(
                        bank["joint"][0][j], bank[arrival][0][j], strict=True
                    )
                )
                if changed and not record["applied"]:
                    raise ValueError("completion changed without a D reorder")
                account.append(
                    dict(
                        client=c,
                        level=w["levels"][j],
                        warm=int(j < exp.WARM),
                        changed=changed,
                        **record,
                    )
                )
        for level, ids in table.blocks(w):
            meta = {"client": c, "model": w["model"], "level": level}
            paths = {m: [m] * len(ids) for m in table.BASE}
            if a.split != "teacher":
                paths["P-only"] = [ablation.get(j, "A") for j in ids]
                # Keep the joint actor's actual P choices. Isolate D instead
                # of comparing to a separately trained P-only controller.
                paths["V19-A"] = [
                    "PA" if behavior.get(j, "A").startswith("P") else "A" for j in ids
                ]
                paths["V19"] = ["joint"] * len(ids)
            if complete:
                for m in run.ARMS:
                    paths[m] = [m] * len(ids)
                paths["bound_P"] = ceiling(bank, ids, ("A", "PA"))
                paths["bound_joint"] = ceiling(bank, ids, joint.ARMS)
                events.extend(interaction(bank, ids, offers, meta))
            base = table.score(bank, ids, paths["UB"])
            for method, arms in paths.items():
                s = table.score(bank, ids, arms)
                if s["n"] != 72:
                    raise ValueError("incomplete test")
                choices = (
                    arms if method != "V19" else [behavior.get(j, "A") for j in ids]
                )
                cells.append(
                    dict(
                        **meta,
                        method=method,
                        choice=" ".join(choices),
                        offers=sum(j in offers for j in ids),
                        **s,
                        **table.effect(s, base),
                    )
                )
        print("compared", a.split, c, flush=True)
    for name, rows in (
        ("cells", cells),
        ("summary", table.prev.summarize(cells)),
        ("interactions", events),
        ("online", account),
    ):
        if rows:
            exp.cal.write(a.root / (name + ".csv"), rows)


if __name__ == "__main__":
    report(run.options())
