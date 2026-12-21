"""Frozen factorial pool replacements on validation, no policy selection."""

import json

import train_servegen_v32 as t

root = t.root / "ablation"


def main():
    final = t.restore("final")
    prior = t.old.restore("final")

    def hybrid(w, role):
        m = t.old.export(prior, w)
        m[role] = t.export(final, w)[role]
        return m

    models = {
        "P32": lambda w: hybrid(w, "prefill"),
        "D32": lambda w: hybrid(w, "decode"),
    }
    records = []
    for split in ("fresh", "validation"):
        data = json.loads((t.root / split / "inputs.json").read_text())
        t.sim.rollout(split, models, data=data, destination=root)
        for w in data:
            ref, _, sha = t.old.read(w, "UB", t.root)
            initial = t.old.score(ref)
            for m in ("V30", "P32", "D32", "V32"):
                paths, _, sig = t.old.read(w, m, root if m in models else t.root)
                assert sig == sha
                scores = t.old.score(paths)
                worst = max(paths, key=lambda p: p["e2e"])
                records.append(
                    dict(
                        split=split,
                        name=w["name"],
                        method=m,
                        **scores,
                        **t.prev.delta(scores, initial),
                        worst=worst["request_id"],
                        max_e2e=worst["e2e"],
                        **{
                            k: worst[k]
                            for k in ("p_wait", "d_wait", "kv_wait", "d_run")
                        },
                    )
                )
        t.sim.write(t.root / "ablation.csv", records)


if __name__ == "__main__":
    main()
