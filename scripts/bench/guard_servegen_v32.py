"""Post-hoc ablation. Do not treat these validation streams as unseen."""

import json

import train_servegen_v32 as t

root = t.root / "guard"


def main():
    model = t.restore("final")

    def protected(w):
        actor = t.export(model, w)
        actor["decode"]["protect_skipped"] = True
        return actor

    rows = []
    for split in ("fresh", "validation"):
        data = json.loads((t.root / split / "inputs.json").read_text())
        t.sim.rollout(split, {"Guard": protected}, data=data, destination=root)
        for w in data:
            ref, _, sha = t.old.read(w, "UB", t.root)
            paths, events, digest = t.old.read(w, "Guard", root)
            assert sha == digest
            for e in events:
                if e["role"] == "decode":
                    assert all(
                        e["x"][i][27] < 1
                        for i in set(range(e["free"])) - set(e["selected"])
                    )
            stats = t.old.score(paths)
            rows.append(
                dict(
                    split=split,
                    name=w["name"],
                    method="Guard",
                    **stats,
                    **t.prev.delta(stats, t.old.score(ref)),
                )
            )
        t.sim.write(t.root / "guard.csv", rows)


if __name__ == "__main__":
    main()
